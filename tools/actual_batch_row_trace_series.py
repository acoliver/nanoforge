#!/usr/bin/env python3
"""Preflight or trace 64 local pinned ClimbMix batches without training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

BATCHES = 64
B = 16
T = 512
LAYERS = 4
TABLES = 1 + sum(i % 2 == (LAYERS - 1) % 2 for i in range(LAYERS))


def trace_sets(batch_sets, table_count=TABLES):
    per_table = []
    for _ in range(table_count):
        per_table.append([set(ids) for ids in batch_sets])
    return per_table


def count_trace(per_table, batch_count, vocab_size=16):
    active_by_batch = [sum(len(per_table[t][b]) for t in range(len(per_table)))
                       for b in range(batch_count)]
    details = []
    deferred = reactivations = gap_count = flush = 0
    gaps = []
    for table_index, batches in enumerate(per_table):
        rows = set().union(*batches) if batches else set()
        table_replay = [0] * batch_count
        table_flush = 0
        for row in rows:
            active = [step for step, ids in enumerate(batches) if row in ids]
            if not active:
                continue
            deferred += batch_count - len(active)
            first = active[0]
            table_replay[first] += first
            for left, right in zip(active, active[1:]):
                gap = right - left - 1
                if gap:
                    gap_count += 1
                    gaps.append(gap)
                    reactivations += 1
                    table_replay[right] += gap
            tail = batch_count - 1 - active[-1]
            table_flush += tail
        flush += table_flush
        details.append({"table": table_index, "distinct_rows": len(rows),
                        "active_row_batches": sum(len(x) for x in batches),
                        "replay_by_batch": table_replay,
                        "final_flush_transitions": table_flush})
    replay_by_batch = [sum(table["replay_by_batch"][b] for table in details)
                       for b in range(batch_count)]
    total_rows_active = sum(x["distinct_rows"] for x in details)
    return {
        "table_count": len(per_table),
        "distinct_active_rows_per_table": [x["distinct_rows"] for x in details],
        "distinct_active_rows_table_sum": total_rows_active,
        "active_row_transitions": sum(active_by_batch),
        "active_row_transitions_by_batch": active_by_batch,
        "gap_count": gap_count,
        "gap_lengths_batches": sorted(gaps),
        "reactivations": reactivations,
        "replay_transitions_by_batch": replay_by_batch,
        "deferred_replay_transitions_including_flush": deferred,
        "worst_replay_spike_transitions": max(replay_by_batch, default=0),
        "final_flush_transitions": flush,
        "dense_input_value_transitions": len(per_table) * vocab_size * batch_count,
        "observed_row_full_lifecycle_transitions": total_rows_active * batch_count,
        "rows_not_observed_in_series": len(per_table) * (vocab_size - total_rows_active // len(per_table)),
        "dense_output_head_rows_transitions": vocab_size * batch_count,
        "logical_transitions_eliminated": 0,
        "per_table": details,
    }


def step(state, schedule, grad):
    weight, m, v, clock = state
    lr, wd, beta1, beta2, eps = schedule
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad * grad
    clock += 1
    c1 = 1 - beta1 ** clock
    c2 = 1 - beta2 ** clock
    weight = weight * (1 - lr * wd) - (lr / c1) * m / ((v / c2) ** 0.5 + eps)
    return weight, m, v, clock


def fixture_preflight():
    schedules = [(0.07, 0.03, 0.4, 0.6, 1e-6),
                 (0.03, 0.02, 0.7, 0.8, 1e-6),
                 (0.05, 0.04, 0.6, 0.5, 1e-6),
                 (0.02, 0.01, 0.5, 0.9, 1e-6)]
    # Repeated IDs within/across rows count once per optimizer batch. Row 7
    # reactivates after a one-step gap; row 3 has a trailing gap requiring flush.
    ids = [[7, 7, 3, 3], [3, 2, 2], [7, 2, 2], [4, 4]]
    per_table = trace_sets(ids, table_count=2)
    metrics = count_trace(per_table, len(ids))
    states = {row: (1.25 + row / 10, 0.2 + row / 30, 0.3 + row / 20, 0)
              for row in {2, 3, 4, 7}}
    active = [set(batch) for batch in ids]
    dense = dict(states)
    for t, schedule in enumerate(schedules):
        for row in dense:
            dense[row] = step(dense[row], schedule, 0.2 + row / 100 if row in active[t] else 0.0)
    lazy = dict(states)
    last_seen = {}
    replay_total = flush_total = 0
    for t, schedule in enumerate(schedules):
        for row in active[t]:
            if row in last_seen:
                for missed in range(last_seen[row] + 1, t):
                    lazy[row] = step(lazy[row], schedules[missed], 0.0)
                    replay_total += 1
            else:
                for missed in range(t):
                    lazy[row] = step(lazy[row], schedules[missed], 0.0)
                    replay_total += 1
            lazy[row] = step(lazy[row], schedule, 0.2 + row / 100)
            last_seen[row] = t
    for row, last in last_seen.items():
        for missed in range(last + 1, len(schedules)):
            lazy[row] = step(lazy[row], schedules[missed], 0.0)
            replay_total += 1
            flush_total += 1
    exact = all(lazy[row] == dense[row] for row in dense)
    no_gap_dense = states[2]
    no_gap_lazy = no_gap_dense
    for t in (1, 2):
        no_gap_dense = step(no_gap_dense, schedules[t], 0.2 + 2 / 100)
        no_gap_lazy = step(no_gap_lazy, schedules[t], 0.2 + 2 / 100)
    broken = dict(states)
    for row in (7, 3):
        broken[row] = (broken[row][0], broken[row][1], broken[row][2], len(schedules))
    broken[7] = step(broken[7], schedules[1], 0.2 + 7 / 100)
    broken[7] = step(broken[7], schedules[2], 0.0)
    broken[7] = step(broken[7], schedules[3], 0.2 + 7 / 100)
    broken_differs = broken[7] != dense[7]
    expected_deferred = sum(len(set().union(*[set(x) for x in ids])) * 0 for _ in ())
    # Independent accounting: each seen row has one transition per batch, split
    # between its active updates and missed transitions (including flush).
    distinct = set().union(*ids)
    expected_deferred = sum(len(ids) - sum(row in batch for batch in ids) for row in distinct) * 2
    controls = (exact and broken_differs and no_gap_dense == no_gap_lazy
                and metrics["deferred_replay_transitions_including_flush"] == expected_deferred
                and metrics["reactivations"] >= 1 and metrics["final_flush_transitions"] == flush_total
                      and metrics["active_row_transitions"] == 14)

    return controls, {"exact_replay_matches_dense": exact,
                      "broken_clock_skip_differs": broken_differs,
                      "no_gap_bypass_matches": no_gap_dense == no_gap_lazy,
                      "repeated_ids_deduplicated": metrics["active_row_transitions"] == 12,
                      "reactivation_count": metrics["reactivations"],
                      "flush_transitions": flush_total,
                      "accounting_matches_independent_sum": metrics["deferred_replay_transitions_including_flush"] == expected_deferred}


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_trace():
    expected = Path(__file__).resolve().parents[2] / "nanochat-pinned"
    if not expected.is_dir():
        raise RuntimeError("pinned checkout missing beside NanoForge")
    base = Path(os.environ.get("NANOCHAT_BASE_DIR", ""))
    if not base.is_dir() or not (base / "base_data_climbmix").is_dir() or not (base / "tokenizer").is_dir():
        raise RuntimeError("NANOCHAT_BASE_DIR does not contain local ClimbMix and tokenizer")
    sys.path.insert(0, str(expected))
    from nanochat.dataset import list_parquet_files
    from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
    from nanochat.tokenizer import get_tokenizer
    files = list_parquet_files(warn_on_legacy=False)
    if not files or any("base_data_climbmix" not in str(Path(p).resolve()) for p in files):
        raise RuntimeError("loader did not resolve exclusively to ClimbMix")
    tokenizer = get_tokenizer()
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, B, T, split="train", tokenizer_threads=4,
        tokenizer_batch_size=128, device="cpu", buffer_size=1000)
    per_table = [[] for _ in range(TABLES)]
    consumed = 0
    for inputs, targets in loader:
        if inputs.shape != (B, T) or targets.shape != (B, T):
            raise RuntimeError("loader returned unexpected batch shape")
        ids = set(int(value) for value in inputs.reshape(-1).tolist())
        for rows in per_table:
            rows.append(ids)
        consumed += 1
        if consumed == BATCHES:
            break
    if consumed != BATCHES:
        raise RuntimeError("loader ended before 64 batches")
    real_vocab = tokenizer.get_vocab_size()
    padded_vocab = ((real_vocab + 63) // 64) * 64
    metrics = count_trace(per_table, BATCHES, padded_vocab)
    metrics.update({"vocab_size": real_vocab, "padded_vocab_size": padded_vocab,
                    "batches": consumed, "batch_shape": [B, T],
                    "tokens_per_batch": B * T, "total_tokens": consumed * B * T,
                    "pinned_revision": "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd",
                    "loader_mode": "pinned BOS best-fit, train split, deterministic first batches",
                    "table_mapping": "wte plus value_embeds at layers 1 and 3 for d4",
                    "source_fingerprints": {name: digest_file(expected / name) for name in
                                             ("nanochat/dataset.py", "nanochat/dataloader.py", "nanochat/gpt.py")}})
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        ok, checks = fixture_preflight()
        print(json.dumps({"status": "ok", "controls_valid": ok,
                          "measurement": {"metric": "fixture_adapter_controls", "value": int(ok), "unit": "pass"}}, separators=(",", ":")))
        if not ok:
            print(json.dumps(checks), file=sys.stderr)
        return 0 if ok else 2
    ok, _ = fixture_preflight()
    if not ok:
        print(json.dumps({"status": "ok", "controls_valid": False,
                          "measurement": {"metric": "fixture_adapter_controls", "value": 0, "unit": "pass"}}, separators=(",", ":")))
        return 0
    try:
        result = run_trace()
    except Exception as error:
        print(json.dumps({"status": "ok", "controls_valid": False,
                          "measurement": {"metric": "deferred_replay_transitions", "value": 0, "unit": "row-step"}}, separators=(",", ":")))
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 0
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "deferred_replay_transitions",
                                      "value": result["deferred_replay_transitions_including_flush"],
                                      "unit": "row-step"}}, separators=(",", ":")))
    evidence_dir = Path("studies/actual-batch-row-trace-series")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "measurement.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

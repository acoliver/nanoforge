#!/usr/bin/env python3
"""Prospective update-256 frozen-head neighbor reconstruction comparison."""

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0])
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_token_bytes, get_tokenizer
from model_bpb import validate_token_bytes
from neighbor_fit_window import _documents, load_model, preflight_model, score_window
from neighbor_head import frozen_head_probabilities, rank_support, reconstruct

BASE = Path(os.environ["NANOCHAT_BASE_DIR"])
HOLDOUT = Path(os.environ["NANOFORGE_HOLDOUT_DIR"])
EXP = BASE / "runs/m4-d4-w256"
TRAIN = HOLDOUT / "shard_00001.parquet"
VALID = BASE / "base_data_climbmix/shard_06542.parquet"
EXPECTED_FILES = {
    "train": "d4cfe1de19f4fd976022a9047458655968bc5583582ec5fa714801ec2be2c93c",
    "valid": "769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94",
    "checkpoint": "bf8f1accd566a71e3e90ea2f4bbb22c53876b00cb77d63896644313b36a41de9",
    "pairs": "ab6e48642c84f6de636bae34e1a1f436a9b7c770968bb2cc4ffc4ed5df6d1884",
}
TRAIN_GROUPS = (52, 53)
TEST_GROUPS = (44,)
SEEDS = (76901, 76902, 76903)
TOP_K = 64
RIDGE = 1e-2
ALPHA = 0.5


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_scores(model, docs, token_bytes, device):
    result = {key: [] for key in ("base", "prefix", "target", "bytes", "doc")}
    byte_tensor = torch.as_tensor(token_bytes, device=device)
    for digest, tokens in docs:
        ids = torch.tensor(tokens, dtype=torch.long, device=device)
        for start in range(0, len(tokens) - 1, model.config.sequence_len):
            end = min(start + model.config.sequence_len, len(tokens) - 1)
            logp, prefix, labels = score_window(model, ids, start, end, len(token_bytes))
            valid = byte_tensor[labels] > 0
            result["base"].extend(logp.gather(-1, labels[:, None]).squeeze(-1)[valid].exp().cpu().numpy())
            result["prefix"].extend(prefix[valid].cpu().numpy())
            result["target"].extend(labels[valid].cpu().numpy())
            result["bytes"].extend(byte_tensor[labels][valid].cpu().numpy())
            result["doc"].extend([digest] * int(valid.sum().item()))
    return {name: np.asarray(values) for name, values in result.items()}


def counts_probability(src, dst, count, vocab, prefixes, targets, alpha=ALPHA):
    global_mass = np.bincount(dst, weights=count, minlength=vocab) + alpha
    global_prior = global_mass / global_mass.sum()
    rows = {}
    for source, target, amount in zip(src, dst, count):
        row = rows.setdefault(int(source), {})
        row[int(target)] = row.get(int(target), 0.0) + float(amount)
    values = np.empty(len(prefixes), dtype=np.float64)
    for index, (prefix, target) in enumerate(zip(prefixes, targets)):
        row = rows.get(int(prefix), {})
        mass = sum(row.values())
        values[index] = (row.get(int(target), 0.0) + alpha * global_prior[int(target)]) / (mass + alpha)
    return values


def map_target_probabilities(tables, mappings, source_ids, targets, eligible):
    index = {int(token): row for row, token in enumerate(eligible)}
    output = {}
    eligible_mask = np.fromiter((int(source) in index for source in source_ids), bool, len(source_ids))
    for method, table in tables.items():
        values = np.full(len(source_ids), np.nan, dtype=np.float64)
        for row_num in np.flatnonzero(eligible_mask):
            source = int(source_ids[row_num])
            neighbors, weights = mappings[method][source]
            neighbor_rows = np.fromiter((index[int(n)] for n in neighbors), dtype=np.int64, count=len(neighbors))
            values[row_num] = np.dot(weights, table[neighbor_rows, int(targets[row_num])])
        output[method] = values
    return output, eligible_mask


def calibrate(base, proposal):
    valid = np.isfinite(proposal) & np.isfinite(base) & (base > 0) & (proposal > 0)
    best_loss, best_weight = -np.log(base[valid]).mean(), 0.0
    for weight in np.linspace(0.0, 1.0, 101):
        mixed = (1 - weight) * base[valid] + weight * proposal[valid]
        loss = -np.log(mixed).mean()
        if loss < best_loss:
            best_loss, best_weight = loss, float(weight)
    return best_weight


def scores_and_bpb(base, proposals, weights, byte_lengths):
    result = {"dense": np.asarray(base, dtype=np.float64)}
    for name, proposal in proposals.items():
        weight = weights[name]
        values = np.where(np.isfinite(proposal), proposal, base)
        result[name] = (1 - weight) * base + weight * values
    denominator = np.log(2) * np.asarray(byte_lengths, dtype=np.float64).sum()
    return result, {name: float(-np.log(np.maximum(values, 1e-300)).sum() / denominator)
                    for name, values in result.items()}


def run(preflight_only=False):
    fingerprints = {"train": sha(TRAIN), "valid": sha(VALID), "checkpoint": sha(EXP / "model_256.pt"),
                    "pairs": sha(EXP / "prefix_pairs.npz"), "gpt_source": sha(SOURCE / "nanochat/gpt.py"),
                    "tokenizer_source": sha(SOURCE / "nanochat/tokenizer.py"),
                    "tokenizer": sha(BASE / "tokenizer/tokenizer.pkl"),
                    "token_bytes": sha(BASE / "tokenizer/token_bytes.pt")}
    for key, expected in EXPECTED_FILES.items():
        if fingerprints[key] != expected:
            raise RuntimeError(f"registered {key} fingerprint mismatch: {fingerprints[key]}")
    if Path(get_base_dir()).resolve() != BASE.resolve():
        raise RuntimeError("nanochat dataset loader resolved a different base")
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device="cpu").cpu().numpy().astype(np.int64)
    vocab = tokenizer.get_vocab_size()
    special_ids = {tokenizer.encode_special(token) for token in tokenizer.get_special_tokens()}
    validate_token_bytes(token_bytes, vocab, special_ids)
    config = json.loads((EXP / "manifest.json").read_text())["model_config"]
    model = load_model(EXP / "model_256.pt", config, torch.device("cpu"))
    adapter = preflight_model(model, vocab)
    # Compare a real checkpoint-head adapter on actual token input rows before any split is read.
    pilot_ids = torch.tensor([0, vocab // 3, (2 * vocab) // 3], dtype=torch.long)
    pilot_vectors = model.transformer.wte(pilot_ids).float()
    pilot = frozen_head_probabilities(model, pilot_vectors.detach().numpy(), vocab, chunk_size=2)
    with torch.inference_mode():
        normalized = torch.nn.functional.rms_norm(pilot_vectors, (pilot_vectors.shape[-1],))
        logits = model.lm_head(normalized).float()[..., :vocab]
        expected = torch.softmax(15.0 * torch.tanh(logits / 15.0), dim=-1).cpu().numpy()
    if not np.allclose(pilot, expected, rtol=2e-6, atol=2e-7):
        raise RuntimeError("frozen-head adapter pilot differs from checkpoint head")
    adapter["head_pilot_rows"] = int(len(pilot))
    adapter["head_pilot_max_abs_error"] = float(np.max(np.abs(pilot - expected)))
    if preflight_only:
        disposable = torch.linspace(-1.0, 1.0, 64 * model.config.n_embd).reshape(64, model.config.n_embd)
        full_rows = frozen_head_probabilities(model, disposable, vocab, chunk_size=32)
        if full_rows.shape != (64, vocab) or full_rows.dtype != np.float64:
            raise RuntimeError("full-shape disposable adapter output mismatch")
        if not np.isfinite(full_rows).all() or not np.all(full_rows > 0):
            raise RuntimeError("disposable adapter did not preserve finite full support")
        if not np.allclose(full_rows.sum(axis=1), 1.0, atol=2e-6):
            raise RuntimeError("disposable adapter failed unchanged normalization tolerance")
        print(json.dumps({"status": "ok", "controls_valid": True,
                          "measurement": {"metric": "adapter_preflight", "value": 1.0, "unit": "pass"}}))
        return

    train, train_hashes = _documents(TRAIN, TRAIN_GROUPS, tokenizer, token_bytes)
    test, test_hashes = _documents(VALID, TEST_GROUPS, tokenizer, token_bytes, train_hashes)
    if len(train) != 2048 or len(test) != 1024:
        raise ValueError(f"registered eligible document counts differ: train={len(train)}, heldout={len(test)}")
    train_set_sha = hashlib.sha256("\n".join(sorted(train_hashes)).encode()).hexdigest()
    test_set_sha = hashlib.sha256("\n".join(sorted(test_hashes)).encode()).hexdigest()
    if set(train_hashes) & set(test_hashes):
        raise RuntimeError("train and heldout documents overlap")
    state = torch.load(EXP / "model_256.pt", map_location="cpu", weights_only=True)
    embedding = state["transformer.wte.weight"][:vocab].float().numpy()
    with np.load(EXP / "prefix_pairs.npz") as pairs:
        src, dst, count = (pairs[key].copy() for key in ("source", "target", "count"))
    eligible, support = rank_support(src, count, vocab)
    mappings = reconstruct(embedding, eligible, support, TOP_K, RIDGE, SEEDS[0])

    # One frozen-head probability row per eligible source token, with CPU chunking.
    mapped_vectors = {}
    eligible_index = {int(token): row for row, token in enumerate(eligible)}
    for method, mapping in mappings.items():
        vectors = np.empty((len(eligible), embedding.shape[1]), dtype=np.float32)
        for source, row in eligible_index.items():
            neighbors, weights = mapping[source]
            vectors[row] = np.asarray(weights, dtype=np.float64) @ embedding[neighbors]
        mapped_vectors[method] = frozen_head_probabilities(model, vectors, vocab, chunk_size=32)
    base_for_counts = np.full(vocab, 1.0 / vocab, dtype=np.float64)
    # Validate each precomputed full-support table, not only sampled target entries.
    for table in mapped_vectors.values():
        if table.shape != (len(eligible), vocab) or not np.allclose(table.sum(axis=1), 1, atol=2e-6):
            raise ValueError("candidate table is not full-support normalized")

    calibration = collect_scores(model, train, token_bytes, torch.device("cpu"))
    heldout = collect_scores(model, test, token_bytes, torch.device("cpu"))
    # Source-conditioned mapping: each token source selects its own reconstructed-head row.
    cal_q, cal_eligible = map_target_probabilities(mapped_vectors, mappings, calibration["prefix"],
                                                    calibration["target"], eligible)
    test_q, test_eligible = map_target_probabilities(mapped_vectors, mappings, heldout["prefix"],
                                                      heldout["target"], eligible)
    cal_q["counts"] = counts_probability(src, dst, count, vocab, calibration["prefix"], calibration["target"])
    test_q["counts"] = counts_probability(src, dst, count, vocab, heldout["prefix"], heldout["target"])
    weights = {name: calibrate(calibration["base"], values) for name, values in cal_q.items()}
    probability_rows, bpbs = scores_and_bpb(heldout["base"], test_q, weights, heldout["bytes"])
    controls = ("dense", "counts", "ridge", "similarity", "shuffle")
    strongest = min(controls, key=lambda name: bpbs[name])
    gain = bpbs[strongest] - bpbs["fit"]
    docs = np.unique(heldout["doc"])
    byte_doc = np.asarray([heldout["bytes"][heldout["doc"] == doc].sum() for doc in docs])
    nll = {name: np.asarray([(-np.log(np.maximum(probability_rows[name][heldout["doc"] == doc], 1e-300))).sum()
                             for doc in docs]) for name in ("fit", strongest)}
    intervals = {}
    for seed in SEEDS:
        draws = np.random.default_rng(seed).integers(0, len(docs), size=(10_000, len(docs)))
        delta = (nll[strongest][draws].sum(1) - nll["fit"][draws].sum(1)) / (np.log(2) * byte_doc[draws].sum(1))
        intervals[str(seed)] = [float(np.quantile(delta, .025)), float(np.quantile(delta, .975))]
    evidence = {
        "fingerprints": fingerprints,
        "document_set_sha256": {"training": train_set_sha, "heldout": test_set_sha},
        "documents": {"training": len(train), "heldout": len(test)},
        "checkpoint": "model_256.pt", "checkpoint_update": 256,
        "adapter": adapter, "top_k": TOP_K, "ridge": RIDGE,
        "support_eligible": len(eligible), "support_ranked_by": "frozen pair-count source mass",
        "fit_target": "each source token's frozen input embedding",
        "head_map": "RMSNorm, trained lm_head, first tokenizer-vocab logits, tanh softcap 15, full-support softmax",
        "inference": "CPU, vectorized output-head chunks of 32; full-support candidate rows precomputed once per eligible token and method",
        "coefficient_mass": {method: {"min": float(min(v[1].sum() for v in mapping.values())),
                                       "max": float(max(v[1].sum() for v in mapping.values()))}
                             for method, mapping in mappings.items()},
        "eligible_heldout_fraction": float(test_eligible.mean()),
        "calibration_weights": weights, "bpb": bpbs, "strongest_control": strongest,
        "gain_bpb": float(gain), "bootstrap95_by_seed": intervals,
        "positive_byte_targets": int(len(heldout["target"])), "positive_bytes": int(heldout["bytes"].sum()),
        "controls_normalized": True,
        "limitations": ["One update-256 checkpoint and one heldout row group; document-bootstrap intervals do not estimate training-seed uncertainty.",
                        "Offline conditional scoring only; no training, runtime, or time-to-quality claim."],
    }
    out = ROOT / "studies/neighbor-fit-update256-frozen-head/measurement.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "gain_bpb", "value": float(gain), "unit": "BPB"}}))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args().preflight)

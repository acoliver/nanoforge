"""Fresh one-shot stride-four paired CPU complete-update child."""
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

os.environ["NANOCHAT_DTYPE"] = "float32"
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import torch
import stride_complete_corrected as base
import stride_four_windowed as windowed
from stride_timing_preflight import collect_snapshot as collect_preflight
from stride_timing_window import collect_snapshot, run_seed_with_window

ROOT = Path(__file__).resolve().parents[1]
PINNED = Path(os.environ.get("NANOCHAT_PINNED", ROOT.parent / "nanochat-pinned")).resolve()
STUDY = "stride-four-paired"
CONTROL_DIR = ROOT / "studies" / STUDY
CONTROL_PATH = CONTROL_DIR / "controls.json"
RUN_DIR = ROOT / "runs" / STUDY
SEEDS = (89201, 89202, 89203)
DISPOSABLE = (89200, 89204)
UPDATES = 64
NOISE_LIMIT_PCT = 5.0


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_sources():
    pinned_revision = _git("-C", str(PINNED), "rev-parse", "HEAD")
    if pinned_revision != "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd":
        raise RuntimeError("pinned nanochat revision mismatch")
    gpt_path = PINNED / "nanochat" / "gpt.py"
    blob = _git("-C", str(PINNED), "hash-object", str(gpt_path))
    if Path(base.gpt.__file__).resolve() != gpt_path or _git("-C", str(PINNED), "status", "--porcelain"):
        raise RuntimeError("expected a clean pinned import")
    if not __debug__ or platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("control assertions and Apple Silicon are required")
    if blob != base.BLOB:
        raise RuntimeError("pinned nanochat gpt.py blob mismatch")
    return {"pinned_revision": pinned_revision, "gpt_blob": blob,
            "driver_sha256": _sha(Path(__file__).resolve()),
            "base_harness_sha256": _sha(Path(base.__file__).resolve()),
            "window_helper_sha256": _sha(Path(windowed.__file__).resolve()),
            "timing_window_sha256": _sha(Path(sys.modules["stride_timing_window"].__file__).resolve()),
            "timing_preflight_sha256": _sha(Path(sys.modules["stride_timing_preflight"].__file__).resolve())}


def _hardware(source):
    return {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version(),
            "pytorch": torch.__version__, "dtype": "float32", "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "sequence_length": 512, "batch_size": 1, "labels_per_update": 512,
            "updates_per_arm_seed": UPDATES, "learning_rate": 2e-4, **source}


def _adapter(valid, metric, value):
    return {"status": "ok", "controls_valid": bool(valid),
            "measurement": {"metric": metric, "value": float(value), "unit": "percent"}}


def _save_json_exclusive(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _failure(stage, reason):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / "failure.json"
    if path.exists() or (RUN_DIR / "measurement.json").exists():
        return
    safe_reason = re.sub(r"\b(?:pid|process)\s+\d+\b", "process", reason, flags=re.IGNORECASE)
    evidence = {"study": STUDY, "stage": stage, "source_revision": _git("rev-parse", "HEAD"),
                "failure": safe_reason[:300]}
    with path.open("x", encoding="utf-8") as handle:
        json.dump(evidence, handle, sort_keys=True)
        handle.write("\n")


def _verify_checks(checks):
    if checks != {"bypass_equal_native": True, "causal_cuts": 14,
                  "supervised_labels": 512, "all_candidate_gradients_finite_nonzero": True}:
        raise RuntimeError("incomplete stride controls")


def _controls():
    # Claim the destination before source checks or any harness work.
    try:
        CONTROL_DIR.mkdir(exist_ok=False)
    except OSError as exc:
        reason = f"{type(exc).__name__}: {exc}"
        _failure("controls", reason)
        print(json.dumps(_adapter(False, "dense_dense_control_difference_pct", 0.0),
                         separators=(",", ":")))
        return
    source_revision = _git("rev-parse", "HEAD")
    checks = []
    noise = None
    source = {}
    failure = None
    try:
        source = validate_sources()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        for seed in DISPOSABLE:
            run = base.one_seed(seed, updates=2, validate=True)
            checks.append({"seed": seed, "updates_per_arm": 2, "checks": run["checks"],
                           "paired_initialization_equal": True,
                           "finite_losses": all(math.isfinite(v) for arm in run["step_loss"].values() for v in arm)})
        noise = windowed.dense_noise_control(DISPOSABLE[1])
        for item in checks:
            _verify_checks(item["checks"])
        if any(not item["finite_losses"] for item in checks):
            failure = "disposable bypass, causal, label, gradient, initialization or finite-loss control failed"
        elif not math.isfinite(noise["difference_pct"]) or abs(noise["difference_pct"]) >= NOISE_LIMIT_PCT:
            failure = "absolute dense/dense noise difference was not strictly below 5 percent"
        elif noise.get("seed") != DISPOSABLE[1] or noise.get("left_mean_ns", 0) <= 0 or noise.get("right_mean_ns", 0) <= 0:
            failure = "dense/dense control metrics were incomplete or invalid"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    record = {"study": STUDY, "source_revision": source_revision, "source_checks": source,
              "controls_valid": failure is None, "failure": failure,
              "disposable": checks, "dense_dense": noise,
              "updates_per_disposable_arm": 2, "updates_per_dense_control_arm": UPDATES,
              "noise_absolute_limit_pct_exclusive": NOISE_LIMIT_PCT}
    _save_json_exclusive(CONTROL_PATH, record)
    print(json.dumps(_adapter(failure is None, "dense_dense_control_difference_pct",
                              noise["difference_pct"] if noise and math.isfinite(noise.get("difference_pct", float("nan"))) else 0.0),
                     separators=(",", ":")))


def _committed_controls():
    raw = CONTROL_PATH.read_bytes()
    committed = subprocess.check_output(["git", "show", f"HEAD:{CONTROL_PATH.relative_to(ROOT)}"],
                                        cwd=ROOT)
    if raw != committed:
        raise RuntimeError("control record is not committed byte-for-byte unchanged")
    controls = json.loads(raw)
    if controls.get("controls_valid") is not True or controls.get("updates_per_dense_control_arm") != UPDATES:
        raise RuntimeError("committed control record did not pass")
    if not isinstance(controls.get("dense_dense"), dict):
        raise RuntimeError("committed dense/dense metrics are missing")
    difference = controls["dense_dense"].get("difference_pct")
    if type(difference) not in (int, float) or not math.isfinite(difference) or abs(difference) >= NOISE_LIMIT_PCT:
        raise RuntimeError("committed dense/dense noise criterion failed")
    if controls["study"] != STUDY or [r["seed"] for r in controls["disposable"]] != list(DISPOSABLE):
        raise RuntimeError("control identity mismatch")
    for item in controls["disposable"]:
        _verify_checks(item["checks"])
        if item["updates_per_arm"] != 2 or not item["finite_losses"] or not item["paired_initialization_equal"]:
            raise RuntimeError("incomplete disposable run")
    current = validate_sources()
    if current != controls.get("source_checks"):
        raise RuntimeError("source or pinned input changed after controls")
    return controls, current


def _finite_run(run, seed):
    if run.get("seed") != seed or run.get("checks") is None:
        raise RuntimeError(f"seed {seed} returned an incomplete result")
    _verify_checks(run["checks"])
    if run["order"] != (["dense", "stride4"] if seed % 2 else ["stride4", "dense"]):
        raise RuntimeError("unexpected paired order")
    times, losses = run.get("step_ns", {}), run.get("step_loss", {})
    for arm in ("dense", "stride4"):
        if len(times.get(arm, [])) != UPDATES or len(losses.get(arm, [])) != UPDATES:
            raise RuntimeError(f"seed {seed} has incomplete {arm} timing or loss rows")
        if any(type(value) is not int or value <= 0 for value in times[arm]):
            raise RuntimeError(f"seed {seed} has invalid {arm} timing")
        if any(not math.isfinite(value) for value in losses[arm]):
            raise RuntimeError(f"seed {seed} has nonfinite {arm} loss")
    for key in ("dense", "stride4"):
        if not math.isfinite(run["terminal_training_loss"][key]):
            raise RuntimeError(f"seed {seed} has nonfinite terminal CE")
        if run["parameters"][key] <= 0 or run["adam_state_elements"][key] <= 0:
            raise RuntimeError(f"seed {seed} has invalid state sizes")
    return run


def _measurement():
    if RUN_DIR.exists():
        print(json.dumps(_adapter(False, "complete_update_mean_saving_pct", 0.0),
                         separators=(",", ":")))
        return
    try:
        stage = "committed-controls"
        controls, source = _committed_controls()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        # This is the only timing eligibility snapshot, immediately before seed reservation.
        stage = "preflight"
        preflight = collect_preflight()
        if preflight.get("status") != "eligible":
            raise RuntimeError("timing preflight blocked: " + str(preflight.get("reason", "ineligible")))
        # Claim this one-shot attempt after the eligibility check and before any measured seed.
        stage = "measurement"
        RUN_DIR.mkdir(exist_ok=False)
        runs = []
        pid = os.getpid()
        for seed in SEEDS:
            run = run_seed_with_window(lambda s=seed: base.one_seed(s, updates=UPDATES, validate=True),
                                       lambda: collect_snapshot(pid), pid)
            runs.append(_finite_run(run, seed))
        pairs = []
        for run in runs:
            dense = statistics.mean(run["step_ns"]["dense"])
            stride = statistics.mean(run["step_ns"]["stride4"])
            pairs.append({"seed": run["seed"], "dense_mean_ns": dense, "stride4_mean_ns": stride,
                          "dense_median_ns": statistics.median(run["step_ns"]["dense"]),
                          "stride4_median_ns": statistics.median(run["step_ns"]["stride4"]),
                          "saving_pct": 100 * (dense - stride) / dense})
        savings = [item["saving_pct"] for item in pairs]
        mean = statistics.mean(savings)
        sem = statistics.stdev(savings) / math.sqrt(len(savings))
        dense_mean = statistics.mean(item["dense_mean_ns"] for item in pairs)
        stride_mean = statistics.mean(item["stride4_mean_ns"] for item in pairs)
        totals = {arm: sum(sum(run["step_ns"][arm]) for run in runs) for arm in ("dense", "stride4")}
        cap = 19 * UPDATES * totals["dense"] // (20 * totals["stride4"])
        report = {"study": STUDY, "source_revision": controls["source_revision"],
                  "measurement_revision": _git("rev-parse", "HEAD"), "controls_valid": True,
                  "control_record_sha256": _sha(CONTROL_PATH), "control_results": controls,
                  "preflight": {key: preflight[key] for key in ("status", "cpu_count", "load_1m", "process_count")},
                  "hardware": _hardware(source), "paired": pairs, "mean_saving_pct": mean,
                  "median_saving_pct": statistics.median(savings),
                  "saving_range_pct": [min(savings), max(savings)],
                  "paired_95pct_t_interval_seed_level_df2_pct": [mean - 4.303 * sem, mean + 4.303 * sem],
                  "technical_threshold_pct": 5.0, "technical_pass": mean >= 5.0,
                  "useful_threshold_pct": 10.0, "usefulness_pass": mean >= 10.0,
                  "aggregate_dense_mean_ns": dense_mean, "aggregate_stride4_mean_ns": stride_mean,
                  "measured_update_cap_at_5pct_time_saving": cap,
                  "extra_updates_over_64_cap": cap - UPDATES,
                  "quality_proxy": "terminal training CE on the same synthetic sequence; not held-out quality",
                  "runs": runs}
        _save_json_exclusive(RUN_DIR / "measurement.json", report)
        print(json.dumps(_adapter(True, "complete_update_mean_saving_pct", mean), separators=(",", ":")))
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        _failure(stage, reason)
        print(json.dumps(_adapter(False, "complete_update_mean_saving_pct", 0.0), separators=(",", ":")))


def main():
    if sys.argv[1:] == ["--controls"]:
        _controls()
    elif not sys.argv[1:]:
        _measurement()
    else:
        raise SystemExit("usage: python3 tools/stride_four_paired.py [--controls]")


if __name__ == "__main__":
    main()

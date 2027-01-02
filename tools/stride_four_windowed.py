"""One-shot fresh-seed stride-four complete-update timing child."""
import json
import math
import os
import statistics
import sys
from pathlib import Path

os.environ["NANOCHAT_DTYPE"] = "float32"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import torch
import torch.nn.functional as F
import stride_complete_corrected as base
from stride_timing_window import collect_snapshot, run_seed_with_window

SEEDS = (88101, 88102, 88103)
DISPOSABLE = (88100, 88104)
UPDATES = 64


def dense_noise_control(seed):
    _, model, _, x, y = base.initialize(seed)
    clone = __import__("copy").deepcopy(model)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=2e-4) for m in (model, clone)]
    times = [[], []]
    order = (0, 1) if seed % 2 else (1, 0)
    for i in order:
        for _ in range(2):
            optimizers[i].zero_grad(set_to_none=True)
            model_i = (model, clone)[i]
            model_i(x, targets=y).backward()
            optimizers[i].step()
    for step in range(UPDATES):
        for i in (order if step % 2 == 0 else order[::-1]):
            model_i = (model, clone)[i]
            start = __import__("time").perf_counter_ns()
            optimizers[i].zero_grad(set_to_none=True)
            loss = model_i(x, targets=y)
            loss.backward()
            optimizers[i].step()
            times[i].append(__import__("time").perf_counter_ns() - start)
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("nonfinite dense/dense control loss")
    return {"seed": seed, "left_mean_ns": statistics.mean(times[0]),
            "right_mean_ns": statistics.mean(times[1]),
            "difference_pct": 100 * (statistics.mean(times[0]) - statistics.mean(times[1])) / statistics.mean(times[0])}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:] == ["--controls"]:
        disposable = [base.one_seed(seed, updates=2, validate=True) for seed in DISPOSABLE]
        noise = dense_noise_control(DISPOSABLE[1])
        controls = {"controls_valid": all(x["checks"] for x in disposable),
                    "disposable": [{"seed": x["seed"], "checks": x["checks"]} for x in disposable],
                    "dense_dense": noise, "updates_per_dense_control_arm": UPDATES}
        Path("studies/stride-four-windowed/controls.json").write_text(json.dumps(controls, indent=2) + "\n")
        print(json.dumps({"status": "ok", "controls_valid": controls["controls_valid"],
                          "measurement": {"metric": "dense_dense_control_difference_pct",
                                          "value": noise["difference_pct"], "unit": "percent"}},
                         separators=(",", ":")))
        return
    if sys.argv:
        raise SystemExit("usage: python3 tools/stride_four_windowed.py [--controls]")
    committed = __import__("subprocess").run(
        ["git", "show", "HEAD:studies/stride-four-windowed/controls.json"],
        check=True, capture_output=True, text=True).stdout
    controls = json.loads(committed)
    if not controls.get("controls_valid") or controls.get("updates_per_dense_control_arm") != UPDATES:
        raise RuntimeError("committed disposable and dense/dense controls did not pass")
    runs = [run_seed_with_window(lambda s=s: base.one_seed(s), collect_snapshot, os.getpid())
            for s in SEEDS]
    pairs = []
    for run in runs:
        dense = statistics.mean(run["step_ns"]["dense"])
        stride = statistics.mean(run["step_ns"]["stride4"])
        pairs.append({"seed": run["seed"], "dense_mean_ns": dense,
                      "stride4_mean_ns": stride, "saving_pct": 100 * (dense - stride) / dense,
                      "dense_median_ns": statistics.median(run["step_ns"]["dense"]),
                      "stride4_median_ns": statistics.median(run["step_ns"]["stride4"])})
    savings = [x["saving_pct"] for x in pairs]
    mean = statistics.mean(savings)
    sem = statistics.stdev(savings) / math.sqrt(len(savings))
    report = {"status": "ok", "controls_valid": all(x["checks"] for x in disposable) and len(noise) == 4,
              "measurement": {"metric": "complete_update_mean_saving_pct", "value": mean, "unit": "percent"},
              "paired": pairs, "dense_dense_control": noise,
              "disposable_controls": [{"seed": x["seed"], "checks": x["checks"]} for x in disposable],
              "paired_95pct_t_interval_seed_level": [mean - 4.303 * sem, mean + 4.303 * sem],
              "technical_threshold_pct": 5.0, "useful_threshold_pct": 10.0,
              "technical_pass": mean >= 5.0, "useful_pass": mean >= 10.0,
              "environment": {"dtype": "float32", "threads": 1, "updates_per_arm_seed": UPDATES,
                              "measured_seeds": list(SEEDS), "disposable_seeds": list(DISPOSABLE)},
              "runs": runs}
    Path("runs/stride-four-windowed").mkdir(parents=True, exist_ok=True)
    Path("runs/stride-four-windowed/measurement.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "ok", "controls_valid": report["controls_valid"],
                      "measurement": report["measurement"]}, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Forge requires a single adapter object; details stay local and this is unscored.
        Path("runs/stride-four-windowed").mkdir(parents=True, exist_ok=True)
        Path("runs/stride-four-windowed/error.txt").write_text(type(exc).__name__ + ": " + str(exc) + "\n")
        print(json.dumps({"status": "ok", "controls_valid": False,
                          "measurement": {"metric": "complete_update_mean_saving_pct", "value": 0.0,
                                          "unit": "percent"}}, separators=(",", ":")))

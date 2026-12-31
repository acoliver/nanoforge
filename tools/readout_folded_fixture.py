#!/usr/bin/env python3
"""Deterministic production-shape parity fixture for folded PBF readout scoring."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

SEED = 20261231
ROWS = 64
VOCAB = 50304
TOLERANCE = 2e-4
NLL_TOLERANCE = 2e-6


def standardized(values, mean, scale):
    values = np.asarray(values, dtype=np.float64)
    mean, scale = np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(mean) or mean.shape != scale.shape:
        raise ValueError("invalid standardization dimensions")
    if not np.isfinite(values).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("standardization inputs must be finite")
    if np.any(scale <= 0):
        raise ValueError("standardization scales must be positive")
    return (values - mean) / scale


def interaction_design(remote, local, buckets):
    remote, local = np.asarray(remote), np.asarray(local)
    buckets = np.asarray(buckets, dtype=np.int64)
    if remote.shape != (len(remote), 32) or local.shape != (len(remote), 8):
        raise ValueError("expected aligned remote32 and local8 rows")
    if buckets.shape != (len(remote),) or np.any((buckets < 0) | (buckets > 8)):
        raise ValueError("bucket IDs must align and be in [0, 8]")
    main = np.concatenate((remote, local, np.eye(9, dtype=np.float64)[buckets]), axis=1)
    cross = (remote[:, :, None] * local[:, None, :]).reshape(len(remote), 256)
    return np.concatenate((main, cross), axis=1)


def direct_nested(remote, local, buckets, coefficients, bias):
    design = interaction_design(remote, local, buckets)
    return (design @ coefficients + bias).astype(np.float32)


def folded_nested(remote, local, buckets, coefficients, bias):
    interaction = coefficients[49:]
    slopes = np.einsum("ri,ijv->rjv", remote, interaction.reshape(32, 8, -1), optimize=True)
    result = remote @ coefficients[:32]
    result += local @ coefficients[32:40]
    result += np.eye(9, dtype=np.float64)[buckets] @ coefficients[40:49]
    result += np.einsum("rj,rjv->rv", local, slopes, optimize=True)
    result += bias
    return result.astype(np.float32)


def static_direct(remote, buckets, coefficients, biases):
    result = np.empty((len(remote), coefficients.shape[-1]), dtype=np.float32)
    for row, bucket in enumerate(buckets):
        result[row] = remote[row] @ coefficients[bucket, :32] + biases[bucket]
    return result


def static_cached(remote, buckets, coefficients, biases):
    unique = np.unique(buckets)
    cache = {int(bucket): remote @ coefficients[bucket, :32] + biases[bucket] for bucket in unique}
    return np.stack([cache[int(bucket)][row] for row, bucket in enumerate(buckets)]).astype(np.float32)


def nll(logits, baseline, targets):
    combined = torch.as_tensor(baseline + logits, dtype=torch.float32)
    labels = torch.as_tensor(targets, dtype=torch.long)
    return -F.log_softmax(combined, dim=-1).gather(1, labels[:, None]).squeeze(1).numpy()


def max_error(left, right):
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def run():
    rng = np.random.default_rng(SEED)
    raw_remote = rng.normal(size=(ROWS, 512)).astype(np.float32)
    raw_local = rng.normal(size=(ROWS, 256)).astype(np.float32)
    rmean, lmean = rng.normal(scale=0.1, size=512), rng.normal(scale=0.1, size=256)
    rscale = rng.uniform(0.5, 1.5, size=512)
    lscale = rng.uniform(0.5, 1.5, size=256)
    rbasis = rng.normal(scale=1 / np.sqrt(512), size=(512, 32))
    lbasis = rng.normal(scale=1 / np.sqrt(256), size=(256, 8))
    remote = standardized(raw_remote, rmean, rscale) @ rbasis
    local = standardized(raw_local, lmean, lscale) @ lbasis
    buckets = np.arange(ROWS, dtype=np.int64) % 9
    if np.any(np.bincount(buckets, minlength=9) == 0):
        raise ArithmeticError("all nine buckets must be represented")

    coefficients = rng.normal(scale=0.002, size=(305, VOCAB)).astype(np.float64)
    bias = rng.normal(scale=0.01, size=VOCAB).astype(np.float64)
    static_coef = rng.normal(scale=0.002, size=(9, 33, VOCAB)).astype(np.float64)
    static_bias = rng.normal(scale=0.01, size=(9, VOCAB)).astype(np.float64)
    baseline = rng.normal(scale=0.5, size=(ROWS, VOCAB)).astype(np.float32)
    targets = rng.integers(0, VOCAB, size=ROWS, dtype=np.int64)

    direct = direct_nested(remote, local, buckets, coefficients, bias)
    folded = folded_nested(remote, local, buckets, coefficients, bias)
    static_row = static_direct(remote, buckets, static_coef, static_bias)
    static_cache = static_cached(remote, buckets, static_coef, static_bias)
    wrong_cross = (remote[:, :, None] * local[:, None, :]).transpose(0, 2, 1).reshape(ROWS, 256)
    wrong_design = np.concatenate((interaction_design(remote, local, buckets)[:, :49], wrong_cross), axis=1)
    wrong = (wrong_design @ coefficients + bias).astype(np.float32)

    errors = {
        "nested_correction_max_abs": max_error(direct, folded),
        "nested_nll_max_abs": max_error(nll(direct, baseline, targets), nll(folded, baseline, targets)),
        "static_correction_max_abs": max_error(static_row, static_cache),
        "static_nll_max_abs": max_error(nll(static_row, baseline, targets), nll(static_cache, baseline, targets)),
        "illegal_local_major_correction_max_abs": max_error(direct, wrong),
    }
    finite = all(np.isfinite(value).all() for value in (direct, folded, static_row, static_cache, wrong))
    finite = finite and np.isfinite(nll(direct, baseline, targets)).all()
    error_paths = {}
    for name, call in (
        ("bad_scale", lambda: standardized(raw_remote, rmean, np.zeros_like(rscale))),
        ("bad_bucket", lambda: interaction_design(remote, local, np.full(ROWS, 9))),
        ("bad_dimensions", lambda: interaction_design(remote[:, :31], local, buckets)),
    ):
        try:
            call()
        except ValueError:
            error_paths[name] = "rejected"
        else:
            error_paths[name] = "accepted"
    controls = {
        "all_nine_buckets": len(np.unique(buckets)) == 9,
        "finite_full_vocab_outputs": bool(finite),
        "nested_correction_within_tolerance": errors["nested_correction_max_abs"] <= TOLERANCE,
        "nested_nll_within_tolerance": errors["nested_nll_max_abs"] <= NLL_TOLERANCE,
        "static_correction_within_tolerance": errors["static_correction_max_abs"] <= TOLERANCE,
        "static_nll_within_tolerance": errors["static_nll_max_abs"] <= NLL_TOLERANCE,
        "illegal_order_control_fails_tolerance": errors["illegal_local_major_correction_max_abs"] > TOLERANCE,
        "error_paths_reject": all(value == "rejected" for value in error_paths.values()),
    }
    return {
        "status": "ok" if all(controls.values()) else "controls-failed",
        "controls_valid": all(controls.values()),
        "measurement": {
            "metric": "maximum absolute direct-vs-folded nested correction-logit error",
            "value": errors["nested_correction_max_abs"],
            "unit": "logit",
        },
        "fixture": {"seed": SEED, "rows": ROWS, "vocabulary": VOCAB,
                    "projected_features": {"remote": 32, "local": 8}, "buckets": 9,
                    "dtypes": {"raw_features": "float32", "standardized_projected_features": "float64",
                               "coefficients": "float64", "baseline_logits": "float32",
                               "scored_logits": "float32", "nll": "float32"}},
        "errors": errors,
        "controls": controls,
        "error_paths": error_paths,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(run(), sort_keys=True))

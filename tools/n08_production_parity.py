#!/usr/bin/env python3
"""Synthetic N08 readout adapter; never loads checkpoints, corpora, or Q2 outputs."""

import argparse
import json
import unicodedata

import numpy as np
import torch

CORRECTION_LIMIT = 2e-4
NLL_LIMIT = 2e-6
PROBABILITY_LIMIT = 2e-6
ROWS = 64
VOCAB = 257
SEED = 20261231


def bucket_id(position, preceding_bytes):
    if position == 1:
        return 0
    band = 1 if position <= 8 else 2 if position <= 16 else 3 if position <= 32 else 4
    try:
        text = preceding_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = ""
    final = text[-1:] if text else ""
    punctuation_or_space = bool(final) and (final.isspace() or unicodedata.category(final).startswith("P"))
    return 1 + (band - 1) * 2 + int(punctuation_or_space)


def bucket_rows(token_bytes):
    """Match N08 `_bucket_rows`: prediction positions 1..64, byte at 126+position."""
    if len(token_bytes) < 191:
        raise ValueError("need token-byte entries through index 190")
    return np.asarray([bucket_id(pos, token_bytes[126 + pos]) for pos in range(1, 65)], dtype=np.int64)


def _validate(remote, local, buckets, coefficients, bias):
    remote, local = np.asarray(remote, dtype=np.float64), np.asarray(local, dtype=np.float64)
    buckets = np.asarray(buckets, dtype=np.int64)
    coefficients, bias = np.asarray(coefficients, dtype=np.float64), np.asarray(bias, dtype=np.float64)
    rows = len(remote)
    if remote.shape != (rows, 32) or local.shape != (rows, 8):
        raise ValueError("expected aligned remote32 and local8 features")
    if buckets.shape != (rows,) or np.any((buckets < 0) | (buckets > 8)):
        raise ValueError("bucket IDs must align and be in [0, 8]")
    if coefficients.ndim != 2 or coefficients.shape[0] != 305 or bias.shape != (coefficients.shape[1],):
        raise ValueError("nested head must have 305 rows and matching intercept")
    if not all(np.isfinite(x).all() for x in (remote, local, coefficients, bias)):
        raise ValueError("head inputs must be finite")
    return remote, local, buckets, coefficients, bias


def nested_direct(remote, local, buckets, coefficients, bias):
    r, l, b, c, bias = _validate(remote, local, buckets, coefficients, bias)
    design = np.concatenate((r, l, np.eye(9)[b], (r[:, :, None] * l[:, None, :]).reshape(len(r), 256)), axis=1)
    return (design @ c + bias).astype(np.float32)


def nested_folded(remote, local, buckets, coefficients, bias):
    r, l, b, c, bias = _validate(remote, local, buckets, coefficients, bias)
    result = r @ c[:32] + l @ c[32:40] + np.eye(9)[b] @ c[40:49]
    interaction = c[49:].reshape(32, 8, -1)
    projected = np.einsum("ri,ijv->rjv", r, interaction, optimize=True)
    result += np.einsum("rj,rjv->rv", l, projected, optimize=True)
    return (result + bias).astype(np.float32)


def static_direct(remote, buckets, coefficients, biases):
    r, b = np.asarray(remote, dtype=np.float64), np.asarray(buckets, dtype=np.int64)
    c, bias = np.asarray(coefficients, dtype=np.float64), np.asarray(biases, dtype=np.float64)
    if r.shape != (len(r), 32) or b.shape != (len(r),) or np.any((b < 0) | (b > 8)):
        raise ValueError("invalid static features or buckets")
    if c.ndim != 3 or c.shape[:2] != (9, 32) or bias.shape != (9, c.shape[2]):
        raise ValueError("static heads must have shape [9, 32, vocab]")
    return np.stack([r[i] @ c[bucket] + bias[bucket] for i, bucket in enumerate(b)]).astype(np.float32)


def static_cached(remote, buckets, coefficients, biases):
    r, b = np.asarray(remote, dtype=np.float64), np.asarray(buckets, dtype=np.int64)
    c, bias = np.asarray(coefficients, dtype=np.float64), np.asarray(biases, dtype=np.float64)
    cache = {int(k): r @ c[k] + bias[k] for k in np.unique(b)}
    return np.stack([cache[int(k)][i] for i, k in enumerate(b)]).astype(np.float32)


def normalized_probabilities(baseline, correction):
    logits = torch.as_tensor(baseline, dtype=torch.float32) + torch.as_tensor(correction, dtype=torch.float32)
    return torch.softmax(logits, dim=-1).numpy()


def max_error(left, right):
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))))


def run():
    rng = np.random.default_rng(SEED)
    remote = rng.normal(0, .25, (ROWS, 32)).astype(np.float32)
    local = rng.normal(0, .25, (ROWS, 8)).astype(np.float32)
    buckets = np.arange(ROWS, dtype=np.int64) % 9
    nested_coef = rng.normal(0, .002, (305, VOCAB)).astype(np.float64)
    nested_bias = rng.normal(0, .01, VOCAB).astype(np.float64)
    static_coef = rng.normal(0, .002, (9, 32, VOCAB)).astype(np.float64)
    static_bias = rng.normal(0, .01, (9, VOCAB)).astype(np.float64)
    baseline = rng.normal(0, .5, (ROWS, VOCAB)).astype(np.float32)
    targets = rng.integers(VOCAB, size=ROWS)
    direct = nested_direct(remote, local, buckets, nested_coef, nested_bias)
    folded = nested_folded(remote, local, buckets, nested_coef, nested_bias)
    static = static_direct(remote, buckets, static_coef, static_bias)
    cached = static_cached(remote, buckets, static_coef, static_bias)
    wrong_order = (np.concatenate((remote, local, np.eye(9)[buckets],
                   (remote[:, :, None] * local[:, None, :]).transpose(0, 2, 1).reshape(ROWS, 256)), axis=1)
                   @ nested_coef + nested_bias).astype(np.float32)
    probs_direct, probs_folded = normalized_probabilities(baseline, direct), normalized_probabilities(baseline, folded)
    probs_static, probs_cached = normalized_probabilities(baseline, static), normalized_probabilities(baseline, cached)
    nll = lambda p: -np.log(p[np.arange(ROWS), targets])
    errors = {
        "nested_correction_max_abs": max_error(direct, folded),
        "nested_probability_max_abs": max_error(probs_direct, probs_folded),
        "nested_nll_max_abs": max_error(nll(probs_direct), nll(probs_folded)),
        "static_correction_max_abs": max_error(static, cached),
        "static_probability_max_abs": max_error(probs_static, probs_cached),
        "static_nll_max_abs": max_error(nll(probs_static), nll(probs_cached)),
        "wrong_product_order_correction_max_abs": max_error(direct, wrong_order),
    }
    controls = {
        "all_buckets_covered": len(np.unique(buckets)) == 9,
        "nested_correction_pass": errors["nested_correction_max_abs"] <= CORRECTION_LIMIT,
        "nested_probability_pass": errors["nested_probability_max_abs"] <= PROBABILITY_LIMIT,
        "nested_nll_pass": errors["nested_nll_max_abs"] <= NLL_LIMIT,
        "static_correction_pass": errors["static_correction_max_abs"] <= CORRECTION_LIMIT,
        "static_probability_pass": errors["static_probability_max_abs"] <= PROBABILITY_LIMIT,
        "static_nll_pass": errors["static_nll_max_abs"] <= NLL_LIMIT,
        "wrong_order_control_fails": errors["wrong_product_order_correction_max_abs"] > CORRECTION_LIMIT,
    }
    return {"status": "ok" if all(controls.values()) else "controls-failed", "seed": SEED,
            "rows": ROWS, "vocabulary": VOCAB, "buckets": 9,
            "dtype_contract": "float64 feature/head accumulation, cast correction to float32; float32 baseline and softmax",
            "gates": {"correction_abs_logit": CORRECTION_LIMIT, "probability_abs": PROBABILITY_LIMIT,
                      "nll_abs_nats": NLL_LIMIT}, "errors": errors, "controls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(run(), sort_keys=True))

"""Synthetic per-history readout reuse algebra for a future Q5 parity gate."""

import numpy as np


def _nested_history_terms(remote, coefficients):
    """Fold one history's remote features into an intercept and local slopes."""
    cross = coefficients[49:].reshape(32, 8, -1)
    slopes = coefficients[32:40] + np.einsum("i,ijv->jv", remote, cross, optimize=True)
    return remote @ coefficients[:32], slopes


def _local_projection(local, slopes):
    return local @ slopes


def _static_bucket_term(remote, coefficient, bias):
    return remote @ coefficient + bias


def nested_reuse(remote_by_history, local, buckets, history_ids, valid, coefficients, bias):
    """Score valid positions with one folded local projection per history.

    Feature/head contractions accumulate in float64 and correction logits are
    returned as float32. The folded history slope includes both local-only and
    remote/local interaction terms; bucket coefficients are indexed directly.
    """
    remote = np.asarray(remote_by_history, dtype=np.float64)
    local = np.asarray(local, dtype=np.float64)
    buckets = np.asarray(buckets, dtype=np.int64)
    history_ids = np.asarray(history_ids, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    rows = len(local)
    if remote.ndim != 2 or remote.shape[1] != 32:
        raise ValueError("remote histories must have shape [histories, 32]")
    if local.shape != (rows, 8) or buckets.shape != (rows,) or history_ids.shape != (rows,) or valid.shape != (rows,):
        raise ValueError("position arrays must be aligned with local8 features")
    if np.any((history_ids[valid] < 0) | (history_ids[valid] >= len(remote))):
        raise ValueError("valid positions require a known history")
    if np.any((buckets[valid] < 0) | (buckets[valid] > 8)):
        raise ValueError("valid bucket IDs must be in [0, 8]")
    if coefficients.ndim != 2 or coefficients.shape[0] != 305 or bias.shape != (coefficients.shape[1],):
        raise ValueError("nested head must have 305 rows and matching intercept")
    if not all(np.isfinite(x).all() for x in (remote, local[valid], coefficients, bias)):
        raise ValueError("valid head inputs must be finite")

    output = np.zeros((rows, coefficients.shape[1]), dtype=np.float32)
    for history_id in np.unique(history_ids[valid]):
        positions = np.flatnonzero(valid & (history_ids == history_id))
        remote_bias, slopes = _nested_history_terms(remote[history_id], coefficients)
        local_term = _local_projection(local[positions], slopes)
        output[positions] = (remote_bias + local_term + coefficients[40 + buckets[positions]] + bias).astype(np.float32)
    return output


def static_reuse(remote_by_history, buckets, history_ids, valid, coefficients, biases):
    """Score valid positions with one static contraction per history/bucket pair."""
    remote = np.asarray(remote_by_history, dtype=np.float64)
    buckets = np.asarray(buckets, dtype=np.int64)
    history_ids = np.asarray(history_ids, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    biases = np.asarray(biases, dtype=np.float64)
    rows = len(buckets)
    if remote.ndim != 2 or remote.shape[1] != 32:
        raise ValueError("remote histories must have shape [histories, 32]")
    if buckets.shape != (rows,) or history_ids.shape != (rows,) or valid.shape != (rows,):
        raise ValueError("position arrays must be aligned")
    if np.any((history_ids[valid] < 0) | (history_ids[valid] >= len(remote))):
        raise ValueError("valid positions require a known history")
    if np.any((buckets[valid] < 0) | (buckets[valid] > 8)):
        raise ValueError("valid bucket IDs must be in [0, 8]")
    if coefficients.ndim != 3 or coefficients.shape[:2] != (9, 32) or biases.shape != (9, coefficients.shape[2]):
        raise ValueError("static heads must have shape [9, 32, vocab]")
    if not all(np.isfinite(x).all() for x in (remote, coefficients, biases)):
        raise ValueError("static head inputs must be finite")

    output = np.zeros((rows, coefficients.shape[2]), dtype=np.float32)
    for history_id in np.unique(history_ids[valid]):
        positions_for_history = np.flatnonzero(valid & (history_ids == history_id))
        for bucket in np.unique(buckets[positions_for_history]):
            positions = positions_for_history[buckets[positions_for_history] == bucket]
            correction = _static_bucket_term(remote[history_id], coefficients[bucket], biases[bucket])
            output[positions] = correction.astype(np.float32)
    return output


def normalized_probabilities(baseline, correction):
    """Apply production-style float32 full-support softmax."""
    logits = np.asarray(baseline, dtype=np.float32) + np.asarray(correction, dtype=np.float32)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted, dtype=np.float32)
    return exp / exp.sum(axis=-1, keepdims=True, dtype=np.float32)


def nll(logits, targets, valid):
    """Return float32 log-softmax NLL without forming underflowing probabilities."""
    scores = np.asarray(logits, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    if scores.ndim != 2 or targets.shape != (len(scores),) or valid.shape != (len(scores),):
        raise ValueError("NLL logits, targets, and validity mask must align")
    rows = np.flatnonzero(valid)
    selected = scores[rows]
    shifted = selected - np.max(selected, axis=-1, keepdims=True)
    log_partition = np.log(np.exp(shifted, dtype=np.float32).sum(axis=-1, dtype=np.float32)).astype(np.float32)
    return (log_partition - shifted[np.arange(len(rows)), targets[rows]]).astype(np.float32)

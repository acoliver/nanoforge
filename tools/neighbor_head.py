"""Frozen-head mapping from token embeddings to full-support probabilities."""

import numpy as np
import torch
import torch.nn.functional as F


def simplex(values):
    values = np.asarray(values, dtype=np.float64)
    ordered = np.sort(values)[::-1]
    active = np.flatnonzero(
        ordered - (np.cumsum(ordered) - 1) / (np.arange(len(values)) + 1) > 0
    )
    if not len(active):
        raise ValueError("simplex projection has no active coordinates")
    threshold = (np.cumsum(ordered)[active[-1]] - 1) / (active[-1] + 1)
    return np.maximum(values - threshold, 0.0)


def fit_coefficients(design, target, ridge=0.0, steps=600):
    """Fit simplex weights so the weighted input embeddings reconstruct target."""
    design = np.asarray(design, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if design.ndim != 2 or target.shape != (design.shape[1],) or not len(design):
        raise ValueError("design and target dimensions do not agree")
    if ridge < 0 or not np.isfinite(design).all() or not np.isfinite(target).all():
        raise ValueError("fit inputs must be finite and ridge nonnegative")
    gram = design @ design.T
    rhs = design @ target
    lipschitz = 2 * (np.linalg.norm(gram, ord=2) + ridge)
    if lipschitz == 0:
        return np.full(len(design), 1 / len(design))
    coeff = np.full(len(design), 1 / len(design))
    for _ in range(steps):
        updated = simplex(coeff - (2 * (gram @ coeff - rhs) + 2 * ridge * coeff) / lipschitz)
        if np.max(np.abs(updated - coeff)) < 1e-10:
            return updated
        coeff = updated
    return coeff


def rank_support(src, counts, vocab, limit=2048):
    src = np.asarray(src, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    support = np.bincount(src, weights=counts, minlength=vocab)
    eligible = np.flatnonzero(support > 0)
    order = np.argsort(-support[eligible], kind="stable")[:limit]
    return eligible[order], support


def reconstruct(embedding, eligible, support, k=64, ridge=1e-2, shuffle_seed=76701):
    embedding = np.asarray(embedding, dtype=np.float64)
    unit = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(shuffle_seed)
    shuffled = np.asarray(eligible).copy()
    for start in range(0, len(shuffled), 32):
        rng.shuffle(shuffled[start:start + 32])
    result = {name: {} for name in ("fit", "ridge", "similarity", "shuffle")}
    for source in eligible:
        candidates = eligible[eligible != source]
        if not len(candidates):
            continue
        sim = unit[candidates] @ unit[source]
        neighbors = candidates[np.argsort(-sim, kind="stable")[:min(k, len(candidates))]]
        neighbor_sim = unit[neighbors] @ unit[source]
        design = embedding[neighbors]
        result["fit"][int(source)] = (neighbors, fit_coefficients(design, embedding[source], ridge=0.0))
        result["ridge"][int(source)] = (neighbors, fit_coefficients(design, embedding[source], ridge=ridge))
        sim_weights = np.maximum(neighbor_sim - neighbor_sim.min() + 1e-6, 1e-6)
        result["similarity"][int(source)] = (neighbors, sim_weights / sim_weights.sum())
        shuffled_candidates = np.roll(shuffled, int(np.flatnonzero(eligible == source)[0]))
        shuffled_candidates = shuffled_candidates[shuffled_candidates != source]
        shuffled_neighbors = shuffled_candidates[:len(neighbors)]
        if len(shuffled_neighbors) != len(neighbors):
            raise ValueError("shuffled candidate graph does not preserve neighbor count")
        result["shuffle"][int(source)] = (
            shuffled_neighbors,
            fit_coefficients(embedding[shuffled_neighbors], embedding[source], ridge=ridge),
        )
    return result


@torch.inference_mode()
def frozen_head_probabilities(model, vectors, vocab, chunk_size=32, softcap=15.0):
    """Apply GPT's RMS input normalization, trained head, softcap and full softmax."""
    vectors = torch.as_tensor(vectors, dtype=torch.float32, device="cpu")
    if vectors.ndim != 2 or vectors.shape[1] != model.lm_head.in_features:
        raise ValueError("reconstructed vectors do not match frozen output-head width")
    if not torch.isfinite(vectors).all():
        raise ValueError("reconstructed vectors must be finite")
    head = model.lm_head.cpu().eval()
    rows = []
    for start in range(0, len(vectors), chunk_size):
        normalized = F.rms_norm(vectors[start:start + chunk_size], (vectors.shape[-1],))
        logits = head(normalized).float()[..., :vocab]
        logits = softcap * torch.tanh(logits / softcap)
        rows.append(torch.softmax(logits.to(torch.float64), dim=-1).cpu().numpy())
    probabilities = np.concatenate(rows, axis=0) if rows else np.empty((0, vocab), dtype=np.float64)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1.0, atol=2e-6):
        raise ValueError("frozen-head distributions failed full-support normalization")
    return probabilities


def source_conditioned_probability(table, source_index, neighbors, weights, target):
    if not np.isclose(np.sum(weights), 1.0, atol=1e-8) or np.any(weights < 0):
        raise ValueError("source-conditioned coefficients must be a probability simplex")
    return np.sum(table[np.asarray(neighbors, dtype=np.int64), int(target)] * weights)


def calibrated_mix(dense, proposal, weight):
    dense = np.asarray(dense, dtype=np.float64)
    proposal = np.asarray(proposal, dtype=np.float64)
    if dense.shape != proposal.shape or not 0 <= weight <= 1:
        raise ValueError("invalid calibrated interpolation")
    if not np.allclose(dense.sum(-1), 1, atol=2e-6) or not np.allclose(proposal.sum(-1), 1, atol=2e-6):
        raise ValueError("calibrated interpolation requires normalized distributions")
    return (1 - weight) * dense + weight * proposal

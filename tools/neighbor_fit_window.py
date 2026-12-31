#!/usr/bin/env python3
"""Prospective full-support neighbor-conditional scoring adapter."""
import hashlib
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY_ID = "neighbor-fit-fresh-window"
SOURCE = Path(os.environ.get("PYTHONPATH", str(ROOT.parent / "nanochat")).split(os.pathsep)[0])
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

import numpy as np
import torch
import torch.nn.functional as F

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_token_bytes, get_tokenizer
from model_bpb import validate_token_bytes

BASE = Path(os.environ["NANOCHAT_BASE_DIR"])
HOLDOUT = Path(os.environ["NANOFORGE_HOLDOUT_DIR"])
os.environ["NANOCHAT_DTYPE"] = "float32"
EXP = BASE / "runs/m4-d4-w256"
TRAIN = HOLDOUT / "shard_00001.parquet"
VALID = BASE / "base_data_climbmix/shard_06542.parquet"
EXPECTED = {
    "train": "d4cfe1de19f4fd976022a9047458655968bc5583582ec5fa714801ec2be2c93c",
    "valid": "769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94",
}
CAL_GROUPS = (38, 39)
TEST_GROUPS = (48,)
CAL_SET_SHA = "98cc17a2f209a4bc2144cefe77453cf97695d8a4b9fc1a974659235f4f794435"
TEST_SET_SHA = "456bfc29e41b5d23e340c397ab2553defe7a3625245fbfab3d668989e01d25c4"
SEEDS = (76601, 76602, 76603)
ALPHA = 0.5
RIDGE = 1e-2
TOP_K = 64


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def simplex(values):
    values = np.asarray(values, dtype=np.float64)
    ordered = np.sort(values)[::-1]
    active = np.flatnonzero(ordered - (np.cumsum(ordered) - 1) / (np.arange(len(values)) + 1) > 0)
    if not len(active):
        raise ValueError("simplex projection has no active coordinates")
    threshold = (np.cumsum(ordered)[active[-1]] - 1) / (active[-1] + 1)
    return np.maximum(values - threshold, 0.0)


def fit_coefficients(design, target, ridge=RIDGE, steps=600):
    """Fit nonnegative simplex coefficients to a held-in embedding target."""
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
        next_coeff = simplex(coeff - (2 * (gram @ coeff - rhs) + 2 * ridge * coeff) / lipschitz)
        if np.max(np.abs(next_coeff - coeff)) < 1e-10:
            coeff = next_coeff
            break
        coeff = next_coeff
    return coeff


def conditional_rows(src, dst, counts, vocab, alpha=ALPHA):
    rows = np.full((vocab, vocab), alpha, dtype=np.float64)
    np.add.at(rows, (np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)), np.asarray(counts, dtype=np.float64))
    rows /= rows.sum(axis=1, keepdims=True)
    if not np.isfinite(rows).all() or not np.allclose(rows.sum(1), 1, atol=1e-12):
        raise ValueError("conditional rows are not normalized")
    return rows


class ConditionalCandidates:
    def __init__(self, counts, global_counts, vocab, alpha=ALPHA):
        self.counts = counts
        self.prior = np.asarray(global_counts, dtype=np.float64) + alpha
        self.prior /= self.prior.sum()
        self.vocab = vocab
        self.alpha = alpha

    def probability(self, prefix, target):
        row = self.counts.get(int(prefix), {})
        total = sum(row.values())
        return (row.get(int(target), 0.0) + self.alpha * self.prior[int(target)]) / (total + self.alpha)


def build_candidate_rows(embedding, src, dst, counts, vocab, ridge=RIDGE, k=TOP_K, shuffle_seed=76011):
    """Build full-support conditional models without materializing vocab-squared tables."""
    src, dst, counts = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64), np.asarray(counts, dtype=np.float64)
    rows = {}
    for source, target, amount in zip(src, dst, counts):
        row = rows.setdefault(int(source), {})
        row[int(target)] = row.get(int(target), 0.0) + float(amount)
    global_counts = np.bincount(dst, weights=counts, minlength=vocab)
    embedding = np.asarray(embedding[:vocab], dtype=np.float64)
    if embedding.shape[0] != vocab or not np.isfinite(embedding).all():
        raise ValueError("embedding rows do not cover the tokenizer vocabulary")
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    unit = embedding / np.maximum(norms, 1e-12)
    count_mass = np.bincount(src, weights=counts, minlength=vocab)
    eligible = np.flatnonzero((count_mass > 0) & (np.linalg.norm(embedding, axis=1) > 1e-12))
    eligible = eligible[np.argsort(-count_mass[eligible], kind="stable")[:2048]]
    rng = np.random.default_rng(shuffle_seed)
    shuffled = np.arange(vocab)
    bands = eligible[np.argsort(-count_mass[eligible], kind="stable")]
    for start in range(0, len(bands), 32):
        band = bands[start:start + 32]
        shuffled_band = band.copy()
        rng.shuffle(shuffled_band)
        shuffled[band] = shuffled_band
    specifications = {}
    coeffs = {}
    for prefix in eligible:
        candidates = eligible[eligible != prefix]
        if not len(candidates):
            continue
        similarities = unit[candidates] @ unit[prefix]
        order = np.argsort(-similarities, kind="stable")[:min(k, len(candidates))]
        neighbors, similarities = candidates[order], similarities[order]
        own = rows[int(prefix)]
        total = sum(own.values())
        target = sum((amount * embedding[token] for token, amount in own.items()), np.zeros(embedding.shape[1])) / total
        coeff = fit_coefficients(embedding[neighbors], target, ridge=0.0)
        ridge_coeff = fit_coefficients(embedding[neighbors], target, ridge=ridge)
        sim_coeff = np.maximum(similarities - similarities.min() + 1e-6, 1e-6)
        sim_coeff /= sim_coeff.sum()
        specifications[int(prefix)] = (neighbors, coeff, ridge_coeff, sim_coeff)
        coeffs[int(prefix)] = {"count": int(len(neighbors)), "sum": float(coeff.sum()), "ridge_sum": float(ridge_coeff.sum())}

    class Mixture:
        def __init__(self, base, mixtures):
            self.base, self.mixtures = base, mixtures
        def probability(self, prefix, target):
            if int(prefix) not in self.mixtures:
                return self.base.probability(prefix, target)
            neighbors, weights = self.mixtures[int(prefix)]
            return float(sum(weight * self.base.probability(neighbor, target)
                             for neighbor, weight in zip(neighbors, weights)))

    base = ConditionalCandidates(rows, global_counts, vocab)
    models = {"counts": base}
    for name, coefficient_index in (("fit", 1), ("ridge", 2), ("similarity", 3)):
        mixtures = {prefix: (spec[0], spec[coefficient_index]) for prefix, spec in specifications.items()}
        models[name] = Mixture(base, mixtures)
    shuffled_rows = {prefix: rows[int(shuffled[prefix])] for prefix in specifications}
    models["shuffle"] = ConditionalCandidates(shuffled_rows, global_counts, vocab)
    return models, coeffs


def mix_probabilities(base, proposal, weight):
    base = np.asarray(base, dtype=np.float64)
    proposal = np.asarray(proposal, dtype=np.float64)
    if base.shape != proposal.shape or not 0 <= weight <= 1:
        raise ValueError("invalid mixture inputs")
    if not np.allclose(base.sum(-1), 1, atol=1e-6) or not np.allclose(proposal.sum(-1), 1, atol=1e-6):
        raise ValueError("mixture components must each have full probability mass")
    mixed = (1 - weight) * base + weight * proposal
    if not np.allclose(mixed.sum(-1), 1, atol=1e-6):
        raise ValueError("mixture probability mass is not one")
    return mixed


def calibrate(base, proposals):
    best = {"dense": 0.0}
    base_loss = -np.log(base).mean()
    for name, proposal in proposals.items():
        best_loss, weight = base_loss, 0.0
        for candidate_weight in np.linspace(0, 1, 101):
            mixed = (1 - candidate_weight) * base + candidate_weight * proposal
            loss = -np.log(mixed).mean()
            if loss < best_loss:
                best_loss, weight = loss, float(candidate_weight)
        best[name] = float(weight)
    return best


def bpb(probs, byte_lengths):
    return float(-np.log(np.maximum(probs, 1e-300)).sum() / (np.log(2) * np.asarray(byte_lengths).sum()))


def _documents(path, groups, tokenizer, token_bytes, exclude=()):
    import pyarrow.parquet as pq
    excluded = set(exclude)
    docs, hashes = [], []
    parquet = pq.ParquetFile(path)
    for group in groups:
        for text in parquet.read_row_group(group, columns=["text"]).column("text").to_pylist():
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in excluded:
                raise ValueError("duplicate exact-text document across registered splits")
            if digest in hashes:
                raise ValueError("duplicate text within selected split")
            hashes.append(digest)
            tokens = tokenizer.encode(text, prepend=tokenizer.get_bos_token_id())
            if len(tokens) > 1 and any(token_bytes[token] > 0 for token in tokens[1:]):
                docs.append((digest, tokens))
    return docs, hashes


@torch.inference_mode()
def score_window(model, ids, start, end, vocab):
    if end - start == 1:
        if start == 0:
            inputs = ids[:2].unsqueeze(0)
            logits = model(inputs)[0][:1].float()
            labels = ids[1:2]
            prefixes = ids[:1]
        else:
            inputs = ids[start - 1:end].unsqueeze(0)
            logits = model(inputs)[0][-1:].float()
            labels = ids[end:end + 1]
            prefixes = ids[end - 1:end]
    else:
        inputs = ids[start:end].unsqueeze(0)
        logits = model(inputs)[0].float()
        labels = ids[start + 1:end + 1]
        prefixes = ids[start:end]
    return F.log_softmax(logits[..., :vocab], dim=-1), prefixes, labels


@torch.inference_mode()
def score_documents(model, docs, token_bytes, device):
    probs, prefixes, targets, bytes_list, docids = [], [], [], [], []
    byte_tensor = torch.as_tensor(token_bytes, device=device)
    for digest, tokens in docs:
        ids = torch.tensor(tokens, dtype=torch.long, device=device)
        for start in range(0, len(tokens) - 1, model.config.sequence_len):
            end = min(start + model.config.sequence_len, len(tokens) - 1)
            logp, prefix, labels = score_window(model, ids, start, end, len(token_bytes))
            byte_row = byte_tensor[labels]
            valid = byte_row > 0
            probs.extend(logp.gather(-1, labels[:, None]).squeeze(-1)[valid].exp().cpu().numpy())
            prefixes.extend(prefix[valid].cpu().numpy())
            targets.extend(labels[valid].cpu().numpy())
            bytes_list.extend(byte_row[valid].cpu().numpy())
            docids.extend([digest] * int(valid.sum().item()))
    return {"base": np.asarray(probs), "prefix": np.asarray(prefixes), "target": np.asarray(targets),
            "bytes": np.asarray(bytes_list), "doc": np.asarray(docids)}


def load_model(path, config, device):
    model = GPT(GPTConfig(**config)).to(device=device, dtype=torch.float32)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model




@torch.inference_mode()
def preflight_model(model, vocab):
    device = next(model.parameters()).device
    tokens = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=device)
    logits = model(tokens)
    expected = (1, 4, model.lm_head.out_features)
    if tuple(logits.shape) != expected:
        raise RuntimeError(f"unexpected model adapter shape: {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits[..., :vocab]).all()):
        raise RuntimeError("synthetic full-model adapter produced nonfinite logits")
    return {"shape": list(logits.shape), "finite_classes": vocab}


def parser():
    result = argparse.ArgumentParser()
    result.add_argument("--preflight", action="store_true")
    return result
def preflight():
    actual = {"train": sha(TRAIN), "valid": sha(VALID),
              "model160": sha(EXP / "model_160.pt"), "pairs": sha(EXP / "prefix_pairs.npz"),
              "gpt_source": sha(SOURCE / "nanochat/gpt.py"),
              "tokenizer_source": sha(SOURCE / "nanochat/tokenizer.py"),
              "tokenizer": sha(BASE / "tokenizer/tokenizer.pkl"), "token_bytes": sha(BASE / "tokenizer/token_bytes.pt")}
    if actual["train"] != EXPECTED["train"] or actual["valid"] != EXPECTED["valid"]:
        raise RuntimeError(f"registered data fingerprint mismatch: {actual}")
    if Path(get_base_dir()).resolve() != BASE.resolve():
        raise RuntimeError("nanochat dataset loader resolved a different base")
    return actual


def run(preflight_only=False):
    fingerprints = preflight()
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device="cpu").cpu().numpy().astype(np.int64)
    vocab = tokenizer.get_vocab_size()
    special_ids = {tokenizer.encode_special(token) for token in tokenizer.get_special_tokens()}
    validate_token_bytes(token_bytes, vocab, special_ids)
    config = json.loads((EXP / "manifest.json").read_text())["model_config"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(EXP / "model_160.pt", config, device)
    adapter = preflight_model(model, vocab)
    if preflight_only:
        print(json.dumps({"status": "ok", "controls_valid": True,
                          "measurement": {"metric": "adapter_preflight", "value": 1.0, "unit": "pass"}}))
        return
    train, train_hashes = _documents(TRAIN, CAL_GROUPS, tokenizer, token_bytes)
    heldout, heldout_hashes = _documents(VALID, TEST_GROUPS, tokenizer, token_bytes, train_hashes)
    if len(train) != 2048 or len(heldout) != 1024:
        raise ValueError(f"registered eligible document counts differ: train={len(train)}, heldout={len(heldout)}")
    train_set_sha = hashlib.sha256("\n".join(sorted(train_hashes)).encode()).hexdigest()
    held_set_sha = hashlib.sha256("\n".join(sorted(heldout_hashes)).encode()).hexdigest()
    if train_set_sha != CAL_SET_SHA:
        raise RuntimeError("training document-set fingerprint mismatch")
    if held_set_sha != TEST_SET_SHA:
        raise RuntimeError("heldout document-set fingerprint mismatch")
    state = torch.load(EXP / "model_160.pt", map_location="cpu", weights_only=True)
    embedding = state["transformer.wte.weight"][:vocab].float().numpy()
    with np.load(EXP / "prefix_pairs.npz") as pairs:
        src, dst, counts = (pairs[key].copy() for key in ("source", "target", "count"))
    candidates, coeff_info = build_candidate_rows(embedding, src, dst, counts, vocab)
    @torch.inference_mode()
    def all_scores(docs):
        out = {"base": [], "prefix": [], "target": [], "bytes": [], "doc": []}
        byte_tensor = torch.as_tensor(token_bytes, device=device)
        for digest, tokens in docs:
            ids = torch.tensor(tokens, dtype=torch.long, device=device)
            for start in range(0, len(tokens) - 1, model.config.sequence_len):
                end = min(start + model.config.sequence_len, len(tokens) - 1)
                logp, prefix, labels = score_window(model, ids, start, end, vocab)
                valid = byte_tensor[labels] > 0
                out["base"].extend(logp.gather(-1, labels[:, None]).squeeze(-1)[valid].exp().cpu().numpy())
                out["prefix"].extend(prefix[valid].cpu().numpy())
                out["target"].extend(labels[valid].cpu().numpy())
                out["bytes"].extend(byte_tensor[labels][valid].cpu().numpy())
                out["doc"].extend([digest] * int(valid.sum().item()))
        return {key: np.asarray(value) for key, value in out.items()}
    cal = all_scores(train)
    test = all_scores(heldout)
    cal_q = {name: np.asarray([rows.probability(p, y) for p, y in zip(cal["prefix"], cal["target"])])
             for name, rows in candidates.items()}
    weights = calibrate(cal["base"], cal_q)
    test_q = {name: np.asarray([rows.probability(p, y) for p, y in zip(test["prefix"], test["target"])])
              for name, rows in candidates.items()}
    test_probs = {"dense": test["base"]}
    for name, q in test_q.items():
        # The q distributions have full support; each arm is a probability mixture, not a sparse boost.
        test_probs[name] = (1 - weights[name]) * test["base"] + weights[name] * q
    bpbs = {name: bpb(value, test["bytes"]) for name, value in test_probs.items()}
    controls = ("dense", "counts", "ridge", "similarity", "shuffle")
    strongest = min(controls, key=lambda name: bpbs[name])
    gain = bpbs[strongest] - bpbs["fit"]
    unique = np.unique(test["doc"])
    nll = {name: np.asarray([(-np.log(np.maximum(test_probs[name][test["doc"] == doc], 1e-300))).sum() for doc in unique])
           for name in ("fit", strongest)}
    byte_doc = np.asarray([test["bytes"][test["doc"] == doc].sum() for doc in unique])
    bootstrap95 = {}
    for seed in SEEDS:
        draws = np.random.default_rng(seed).integers(0, len(unique), size=(10_000, len(unique)))
        delta = (nll[strongest][draws].sum(1) - nll["fit"][draws].sum(1)) / (np.log(2) * byte_doc[draws].sum(1))
        bootstrap95[str(seed)] = [float(np.quantile(delta, .025)), float(np.quantile(delta, .975))]
    evidence = {"fingerprints": fingerprints, "document_set_sha256": {"training": train_set_sha, "heldout": held_set_sha},
                "documents": {"training": len(train), "heldout": len(heldout)},
                "tokens": {"valid": int(len(test["target"])), "bytes": int(test["bytes"].sum())},
                "checkpoint": "model_160.pt", "pair_count_raw": int(np.asarray(counts).sum()),
                "fit": {"neighbors": TOP_K, "ridge": RIDGE, "coefficient_rows": len(coeff_info),
                        "mean_coeff_sum": float(np.mean([v["sum"] for v in coeff_info.values()])),
                        "mean_ridge_coeff_sum": float(np.mean([v["ridge_sum"] for v in coeff_info.values()]))},
                "calibration_mixture_weights": weights, "bpb": bpbs, "strongest_control": strongest,
                "gain_bpb": float(gain), "bootstrap95_by_seed": bootstrap95,
                "control_distributions_normalized": {name: all(
                    np.isclose(sum(rows.probability(prefix, token) for token in range(vocab)), 1.0, atol=1e-6)
                    for prefix in (0, 1, 17, 511) if prefix < vocab)
                    for name, rows in candidates.items()},
                "limitations": ["Single frozen update-160 checkpoint; offline conditional scoring only.",
                                "Calibration is the registered training split and is not a training-quality or runtime test.",
                                "Document bootstrap is conditional on one checkpoint and does not quantify seed uncertainty."]}
    out = ROOT / "studies/neighbor-fit-fresh-window/measurement.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "gain_bpb", "value": float(gain), "unit": "BPB"}}))


def main(argv=None):
    args = parser().parse_args(argv)
    run(preflight_only=args.preflight)


if __name__ == "__main__":
    main()

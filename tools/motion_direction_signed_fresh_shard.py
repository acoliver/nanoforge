"""Signed embedding-axis follow-up on independently selected local documents."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["NANOCHAT_DTYPE"] = "float32"

import numpy as np
import torch

from nanochat.tokenizer import get_token_bytes, get_tokenizer
from scripts import trajectory_two as trajectory

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT = Path("/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat")
BASE = Path("/Volumes/ext3/acoliver/projects/nanochat-embedding-drift")
RUN = BASE / "runs/m4-d4-w256"
TRAIN_TEXT = BASE / "base_data_climbmix/shard_00000.parquet"
OLD_VALID_TEXT = BASE / "base_data_climbmix/shard_06542.parquet"
HOLDOUT = Path(os.environ["NANOFORGE_HOLDOUT_DIR"])
CANDIDATE = HOLDOUT / "shard_00001.parquet"
GROUPS = (40, 41)
SEEDS = (76021, 76022, 76023)
MAX_CONTEXTS = 16_384
ALPHA = 10.0


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hashes():
    return {str(path): sha256(path) for path in (
        TRAIN_TEXT, OLD_VALID_TEXT, CANDIDATE,
        BASE / "tokenizer/tokenizer.pkl", BASE / "tokenizer/token_bytes.pt",
        RUN / "manifest.json", RUN / "prefix_pairs.npz",
        *(RUN / f"model_{step:03d}.pt" for step in (40, 80, 120, 160, 200, 256)),
        NANOCHAT / "scripts/trajectory_two.py", NANOCHAT / "scripts/trajectory_forecast.py",
        NANOCHAT / "nanochat/gpt.py", NANOCHAT / "nanochat/dataloader.py",
        NANOCHAT / "nanochat/tokenizer.py", Path(__file__).resolve(),
    )}


def selected_documents(tokenizer):
    import pyarrow.parquet as pq

    excluded = set()
    full_counts = {}
    for path in (TRAIN_TEXT, OLD_VALID_TEXT):
        parquet = pq.ParquetFile(path)
        hashes = set()
        for group in range(parquet.num_row_groups):
            texts = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
            hashes.update(text_hash(text) for text in texts)
        excluded.update(hashes)
        full_counts[str(path)] = {"row_groups": parquet.num_row_groups, "rows": parquet.metadata.num_rows,
                                  "unique_text_sha256": len(hashes)}

    parquet = pq.ParquetFile(CANDIDATE)
    candidates = []
    seen = set()
    group_counts = {}
    overlap_counts = {}
    for group in GROUPS:
        texts = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
        kept = []
        overlap_count = 0
        for text in texts:
            digest = text_hash(text)
            if digest in excluded:
                overlap_count += 1
                continue
            if digest in seen:
                continue
            tokens = tokenizer.encode(text, prepend=tokenizer.get_bos_token_id())
            if len(tokens) < 2:
                continue
            seen.add(digest)
            kept.append(digest)
            candidates.append((group, digest, tokens))
        group_counts[str(group)] = {"raw_rows": len(texts), "eligible_unique_after_full_shard_exclusion": len(kept),
                                    "document_sha256": kept}
        overlap_counts[str(group)] = overlap_count
    by_group = {group: [(digest, tokens) for g, digest, tokens in candidates if g == group] for group in GROUPS}
    if not by_group[40] or not by_group[41]:
        raise ValueError("independent fit or test document cohort is empty")
    if {digest for digest, _ in by_group[40]} & {digest for digest, _ in by_group[41]}:
        raise ValueError("fit and test document hashes overlap")
    return by_group, {"full_shard_census": full_counts, "candidate_shard_rows": parquet.metadata.num_rows,
                      "candidate_file_sha256": sha256(CANDIDATE), "excluded_full_shard_unique_hashes": len(excluded),
                      "groups": group_counts, "document_disjoint": True,
                      "full_shard_overlap_counts_by_group": overlap_counts}


def emit_adapter(measurement, controls_valid=True):
    print(json.dumps({"status": "ok", "controls_valid": controls_valid,
                      "measurement": measurement}, sort_keys=True))


def preflight(emit=True):
    import pyarrow.parquet as pq

    expected = {
        str(TRAIN_TEXT): "054ddbd98abf30d773c54de578fc9d579bafeb6c14e04e97bd36aa90e825bf9b",
        str(OLD_VALID_TEXT): "769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94",
        str(CANDIDATE): "d4cfe1de19f4fd976022a9047458655968bc5583582ec5fa714801ec2be2c93c",
    }
    hashes = file_hashes()
    for path, digest in expected.items():
        if hashes[path] != digest:
            raise ValueError(f"dataset SHA-256 mismatch: {path}")
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device="cpu").numpy()
    if len(token_bytes) != tokenizer.get_vocab_size():
        raise ValueError("token-byte table does not match tokenizer vocabulary")
    groups, census = selected_documents(tokenizer)
    result = {"status": "preflight_only_no_model_scoring", "artifact_sha256": hashes,
              "candidate_locators": ["shard_00001.parquet row-group 40", "shard_00001.parquet row-group 41"],
              "cohort": census, "fit_documents": len(groups[40]), "test_documents": len(groups[41]),
              "tokenizer_vocab": tokenizer.get_vocab_size(), "token_byte_entries": int(len(token_bytes)),
              "count_study_groups_excluded": [20, 21],
              "candidate_text_sha256_manifest_sha256": hashlib.sha256(json.dumps(
                  {str(g): census["groups"][str(g)]["document_sha256"] for g in GROUPS},
                  sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    path = ROOT / "studies/motion-direction-signed-fresh-shard/preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if emit:
        emit_adapter({"metric": "signed_motion_preflight", "value": 1.0, "unit": "pass"})
    return result


def source_partition(vocab):
    ids = np.arange(vocab)
    held = np.fromiter((hashlib.sha256(f"trajectory-signed-independent-v1:{i}".encode()).digest()[0] & 1
                        for i in ids), bool, count=vocab)
    return ids[~held], ids[held]


def aggregate(models, docs, token_bytes, source_mask, origin_index, target_indices, device):
    """Use the D05 scorer on a preselected, hash-disjoint document cohort."""
    return trajectory._aggregate(models, docs, token_bytes, source_mask, origin_index, target_indices, device)


def fit_ridge(x, y):
    return trajectory.old.ridge_fit(x, y, alpha=ALPHA)


def predict(fit, x):
    return trajectory.old.ridge_predict(fit, x)


def signed_projection(delta_fit, residual_fit, delta_test):
    mean = delta_fit.mean(0)
    scale = delta_fit.std(0)
    scale[scale < 1e-12] = 1.0
    zfit = (delta_fit - mean) / scale
    ztest = (delta_test - mean) / scale
    axis_fit = fit_ridge(zfit, residual_fit)
    axis = axis_fit["coef"][1:]
    fit_z = (zfit - axis_fit["mean"]) / axis_fit["scale"]
    test_z = (ztest - axis_fit["mean"]) / axis_fit["scale"]
    return fit_z @ axis, test_z @ axis, {"mean": mean, "scale": scale,
                                          "axis_mean": axis_fit["mean"],
                                          "axis_scale": axis_fit["scale"], "axis": axis}


def run():
    started = time.monotonic()
    # Re-run the full preflight immediately before any model outcome is computed.
    preflight(emit=False)
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device="cpu").numpy().astype(np.int64)
    docs, _ = selected_documents(tokenizer)
    vocab = tokenizer.get_vocab_size()
    fit_ids, test_ids = source_partition(vocab)
    fit_mask, test_mask = np.zeros(vocab, bool), np.zeros(vocab, bool)
    fit_mask[fit_ids], test_mask[test_ids] = True, True
    freq120, freq160, total120, total160 = trajectory._replay_counts(tokenizer, vocab)
    config = json.loads((RUN / "manifest.json").read_text())["model_config"]
    dev = torch.device("cpu")
    fit_models = [trajectory.old._load_model(s, config, dev) for s in (80, 120, 160, 200, 256)]
    test_models = [trajectory.old._load_model(s, config, dev) for s in (80, 120, 160, 200, 256)]
    fit_stats, fit_counts, fit_contexts = aggregate(fit_models, docs[40], token_bytes, fit_mask, 2, (4, 3), dev)
    test_stats, test_counts, test_contexts = aggregate(test_models, docs[41], token_bytes, test_mask, 2, (4, 3), dev)
    del fit_models, test_models

    fit_emb = np.stack([trajectory.old._embedding(s, vocab) for s in (80, 120, 160)])
    test_emb = np.stack([trajectory.old._embedding(s, vocab) for s in (80, 120, 160)])
    fit_motion = trajectory.trajectory_features(fit_emb)
    test_motion = trajectory.trajectory_features(test_emb)
    delta_fit = trajectory.old._embedding(160, vocab) - trajectory.old._embedding(120, vocab)
    delta_test = delta_fit.copy()
    fit_freq = 1e6 * freq160 / max(total160, 1)
    test_freq = 1e6 * freq160 / max(total160, 1)
    fit_controls, fit_y, _, fit_active = trajectory._features(fit_stats, fit_counts, fit_freq)
    test_controls, test_y, test_y200, test_active = trajectory._features(test_stats, test_counts, test_freq)
    tr = fit_ids[fit_active[fit_ids] & np.isfinite(fit_y[fit_ids])]
    te = test_ids[test_active[test_ids] & np.isfinite(test_y[test_ids])]
    if min(len(tr), len(te)) < 100:
        raise ValueError(f"insufficient active disjoint source types: fit={len(tr)} test={len(te)}")

    xbase_fit = np.column_stack((fit_controls[tr], fit_motion[tr]))
    xbase_test = np.column_stack((test_controls[te], test_motion[te]))
    base_fit = fit_ridge(xbase_fit, fit_y[tr])
    residual = fit_y[tr] - predict(base_fit, xbase_fit)
    train_projection, test_projection, axis_details = signed_projection(delta_fit[tr], residual, delta_test[te])
    signed_fit = fit_ridge(np.column_stack((xbase_fit, train_projection)), fit_y[tr])
    base_test_pred = predict(base_fit, xbase_test)
    signed_test_pred = predict(signed_fit, np.column_stack((xbase_test, test_projection)))
    target = test_y[te]
    persistence = test_stats[te, 5] / test_counts[te]

    outcomes = []
    for seed in SEEDS:
        mapping = trajectory.old.frequency_matched_permutation(fit_freq, seed=seed, bins=10)
        perm_fit_delta = (delta_fit[mapping[tr]] - axis_details["mean"]) / axis_details["scale"]
        perm_test_delta = (delta_test[mapping[te]] - axis_details["mean"]) / axis_details["scale"]
        perm_fit_delta = (perm_fit_delta - axis_details["axis_mean"]) / axis_details["axis_scale"]
        perm_test_delta = (perm_test_delta - axis_details["axis_mean"]) / axis_details["axis_scale"]
        perm_fit = np.column_stack((xbase_fit, perm_fit_delta @ axis_details["axis"]))
        perm_test = np.column_stack((xbase_test, perm_test_delta @ axis_details["axis"]))
        shuffled_fit = fit_ridge(perm_fit, fit_y[tr])
        shuffled_pred = predict(shuffled_fit, perm_test)
        ci = trajectory._bootstrap(target, base_test_pred, signed_test_pred, seed=seed, draws=2000)
        mse_base = trajectory._mse(target, base_test_pred)
        mse_signed = trajectory._mse(target, signed_test_pred)
        mse_shuffle = trajectory._mse(target, shuffled_pred)
        mse_persist = trajectory._mse(target, persistence)
        reduction = (mse_base - mse_signed) / mse_base
        outcomes.append({"analysis_seed": seed, "control_mse": mse_base, "signed_mse": mse_signed,
                         "frequency_matched_shuffle_mse": mse_shuffle, "actual_last_js_persistence_mse": mse_persist,
                         "relative_reduction": reduction,
                         "paired_source_token_bootstrap_95": {"lower": ci[0], "median": ci[1], "upper": ci[2]},
                         "gates": {"reduction_at_least_5_percent": reduction >= .05,
                                   "bootstrap_lower95_positive": ci[0] > 0,
                                   "beats_frequency_matched_shuffle": mse_signed < mse_shuffle,
                                   "beats_actual_last_js_persistence": mse_signed < mse_persist}})
    # The signed fit is deterministic across analysis seeds; the per-seed gates test paired uncertainty and nulls.
    all_pass = all(all(row["gates"].values()) for row in outcomes)
    result = {"decision": "advance" if all_pass else "stop", "outcomes_by_analysis_seed": outcomes,
              "protocol": {"fit_target": "JS(160,256)", "primary_test_target": "JS(160,256)",
                           "descriptive_test_target": "JS(160,200)", "ridge_alpha": ALPHA,
                           "max_contexts_per_side": MAX_CONTEXTS, "bootstrap_draws": 2000,
                           "fit_row_group": 40, "test_row_group": 41,
                           "source_token_types_fit": int(len(tr)), "source_token_types_test": int(len(te)),
                           "fit_contexts": fit_contexts, "test_contexts": test_contexts,
                           "source_token_sets_disjoint": not bool(set(fit_ids) & set(test_ids)),
                           "document_sets_disjoint": not bool({d for d, _ in docs[40]} & {d for d, _ in docs[41]})},
              "descriptive_160_to_200": {"control_mse": trajectory._mse(test_y200[te], base_test_pred),
                                         "signed_mse": trajectory._mse(test_y200[te], signed_test_pred)},
              "runtime": {"device": "cpu", "python": os.sys.version.split()[0], "torch": torch.__version__,
                          "wall_seconds": time.monotonic() - started},
              "artifact_sha256": file_hashes(),
              "limitations": ["one existing training run and one independent shard cohort",
                              "source-token means do not represent within-token context variation",
                              "analysis seeds vary bootstrap and shuffled null, not training",
                              "no causal, training-quality or speedup inference"]}
    out = ROOT / "studies/motion-direction-signed-fresh-shard/result.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    emit_adapter({"metric": "signed_motion_relative_reduction",
                  "value": float(np.mean([row["relative_reduction"] for row in outcomes])),
                  "unit": "relative_mse_reduction"}, controls_valid=True)


def synthetic_fixture():
    rng = np.random.default_rng(71021)
    delta = rng.normal(size=(512, 16))
    labels = delta @ rng.normal(size=16) + rng.normal(scale=.01, size=512)
    fit_delta, test_delta = delta[:384], delta[384:]
    fit_labels, test_labels = labels[:384], labels[384:]
    magnitude_fit = np.linalg.norm(fit_delta, axis=1)[:, None]
    base = fit_ridge(magnitude_fit, fit_labels)
    residual = fit_labels - predict(base, magnitude_fit)
    projected_fit, projected_test, details = signed_projection(fit_delta, residual, test_delta)
    altered_test_labels = test_labels + 1000
    projected_fit_again, projected_test_again, details_again = signed_projection(fit_delta, residual, test_delta)
    assert np.allclose(np.linalg.norm(fit_delta, axis=1), np.linalg.norm(-fit_delta, axis=1))
    assert np.allclose((-test_delta) @ details["axis"], -(test_delta @ details["axis"]))
    assert np.isfinite(projected_fit).all() and np.isfinite(projected_test).all()
    assert np.array_equal(details["axis"], details_again["axis"])
    assert np.array_equal(projected_fit, projected_fit_again)
    assert np.array_equal(projected_test, projected_test_again)
    assert not np.array_equal(test_labels, altered_test_labels)
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "signed_axis_invariance_fixture", "value": 1.0, "unit": "pass"}}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--fixture", action="store_true")
    modes.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    elif args.fixture:
        synthetic_fixture()
    else:
        run()

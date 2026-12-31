#!/usr/bin/env python3
"""Verify archived Q2 replay outputs without importing or running a model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REFERENCE_SHA256 = {
    "document-hashes.json": "a569176c2d584e610213acc7c99dcea357a4e4347cfb97e4fbb8fbaccf9c937f",
    "nll-arrays.npz": "56d7251aec862da340cd93dcc19acd14dad8024ef0850371b68dfc9a35e8a627",
}
LOSS_LIMIT = 2e-6
CORRECTION_LIMIT = 2e-4
LOSS_KEYS = 7
REQUIRED_CONTROL = "replay_nested_wrong_remote"


class VerificationError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"invalid or missing JSON: {path.name}") from exc


def max_abs(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise VerificationError("comparison arrays have invalid shape or non-finite values")
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def supervisor_result(supervisor_log):
    if not supervisor_log.exists():
        return "pending", "supervisor terminal marker absent"
    try:
        lines = supervisor_log.read_text().splitlines()
    except OSError as exc:
        raise VerificationError("cannot read supervisor log") from exc
    if not lines or lines[0] != "START 13ab264":
        return "failed", "supervisor log has wrong or missing revision marker"

    complete = [index for index, line in enumerate(lines) if line == "Q2 COMPLETE"]
    failed = [index for index, line in enumerate(lines) if line == "Q2 FAILED"]
    if complete and failed:
        return "failed", "supervisor log has contradictory terminal markers"
    if len(complete) > 1 or len(failed) > 1:
        return "failed", "supervisor log has repeated terminal markers"
    if complete:
        return "success", None
    if failed:
        if not any(line.strip() for line in lines[failed[0] + 1:]):
            return "failed", "supervisor failure marker lacks traceback"
        return "failed", "supervisor reported failure"
    return "pending", "supervisor terminal marker absent"


def verify(reference_dir, output_dir, supervisor_log):
    result = {"schema": "nanochat.q2-closeout.v1", "status": "pending", "credit": False}
    status, reason = supervisor_result(supervisor_log)
    if status != "success":
        result.update(status=status, reason=reason)
        return result

    hashes = {}
    for name, expected in REFERENCE_SHA256.items():
        path = reference_dir / name
        actual = sha256(path) if path.is_file() else None
        hashes[name] = actual
        if actual != expected:
            raise VerificationError(f"reference SHA-256 mismatch: {name}")

    ids = load_json(reference_dir / "document-hashes.json")
    calibration, evaluation = ids.get("calibration"), ids.get("evaluation")
    if (not isinstance(calibration, list) or not isinstance(evaluation, list)
            or len(calibration) != 1024 or len(evaluation) != 512
            or len(set(calibration + evaluation)) != 1536):
        raise VerificationError("reference ordered split is invalid")

    replay_ids = load_json(output_dir / "document-hashes.json")
    if replay_ids.get("calibration") != calibration or replay_ids.get("evaluation") != evaluation:
        raise VerificationError("replay ordered split differs from reference")

    exclusion_fields = ("intersection_counts", "calibration_evaluation",
                        "unique_evaluation", "eligible_source_documents")
    reference_leakage = load_json(reference_dir / "leakage-checks.json")
    replay_leakage = load_json(output_dir / "leakage-checks.json")
    if any(field not in reference_leakage or replay_leakage.get(field) != reference_leakage[field]
           for field in exclusion_fields):
        raise VerificationError("replay exclusion checks differ from reference")

    heads_path = output_dir / "heads.npz"
    if not heads_path.is_file():
        raise VerificationError("missing replay heads fingerprint")
    heads_fingerprint = sha256(heads_path)

    reference_path = reference_dir / "nll-arrays.npz"
    output_path = output_dir / "nll-arrays.npz"
    try:
        with np.load(reference_path, allow_pickle=False) as ref, np.load(output_path, allow_pickle=False) as out:
            if set(ref.files) != set(out.files) or len(ref.files) != LOSS_KEYS or REQUIRED_CONTROL not in ref.files:
                raise VerificationError("loss-array names do not match the seven-array reference schema")
            if any(ref[k].shape != (512, 64) or out[k].shape != (512, 64)
                   or ref[k].dtype != np.float32 or out[k].dtype != np.float32 for k in ref.files):
                raise VerificationError("loss arrays must be finite [512, 64] float32")
            direct = {key: max_abs(ref[key], out[key]) for key in sorted(ref.files)}
    except (OSError, ValueError) as exc:
        if isinstance(exc, VerificationError):
            raise
        raise VerificationError("cannot read replay loss arrays") from exc
    if max(direct.values()) > LOSS_LIMIT:
        raise VerificationError("direct replay differs from archived losses")

    parity = load_json(output_dir / "parity.json")
    recorded_direct = parity.get("direct")
    if not isinstance(recorded_direct, dict) or set(recorded_direct) != set(direct):
        raise VerificationError("recorded direct parity keys differ from reference arrays")
    for key, measured in direct.items():
        if not np.isfinite(recorded_direct[key]) or abs(float(recorded_direct[key]) - measured) > 1e-12:
            raise VerificationError(f"recorded direct parity mismatch: {key}")
    corrections, nll = parity.get("correction"), parity.get("nll")
    pairs = ("replay_nested", "replay_static")
    if not isinstance(corrections, dict) or not isinstance(nll, dict):
        raise VerificationError("missing folded/static pair comparisons")
    for pair in pairs:
        if pair not in corrections or pair not in nll:
            raise VerificationError(f"missing pair comparison: {pair}")
        for value, limit in ((corrections[pair], CORRECTION_LIMIT), (nll[pair], LOSS_LIMIT)):
            if not np.isfinite(value) or float(value) < 0 or float(value) > limit:
                raise VerificationError(f"pair tolerance failed: {pair}")

    result.update(status="pass", credit=True, reference_sha256=hashes,
                  output_sha256={name: sha256(output_dir / name)
                                 for name in ("nll-arrays.npz", "parity.json")},
                  heads_sha256_fingerprint=heads_fingerprint,
                  ordered_split={"calibration": 1024, "evaluation": 512},
                  exclusion_checks={field: reference_leakage[field]
                                    for field in exclusion_fields},
                  direct_loss_max_abs=direct,
                  limits={"direct_nll": LOSS_LIMIT, "pair_nll": LOSS_LIMIT,
                          "correction_logits": CORRECTION_LIMIT},
                  pair_max_abs={"correction": {k: corrections[k] for k in pairs},
                                "nll": {k: nll[k] for k in pairs}},
                  scope="scoring parity only; production correction arrays were not exported or independently inspected")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="archived reference directory")
    parser.add_argument("--output", type=Path, required=True, help="completed q2_replay output directory")
    parser.add_argument("--supervisor-log", type=Path, required=True,
                        help="frozen supervisor plain-text log; standalone Q2 COMPLETE enables checks")
    args = parser.parse_args()
    try:
        decision = verify(args.reference, args.output, args.supervisor_log)
    except VerificationError as exc:
        decision = {"schema": "nanochat.q2-closeout.v1", "status": "failed", "credit": False,
                    "reason": str(exc)}
    print(json.dumps(decision, sort_keys=True, allow_nan=False))
    return 0 if decision["status"] in ("pass", "pending") else 1


if __name__ == "__main__":
    raise SystemExit(main())

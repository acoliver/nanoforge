import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import q2_closeout as closeout


class CloseoutTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / ".scratch/test-tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)
        self.reference, self.output = self.root / "reference", self.root / "output"
        self.reference.mkdir()
        self.output.mkdir()
        self.supervisor_log = self.root / "supervisor.log"
        (self.reference / "document-hashes.json").write_text(json.dumps({
            "calibration": [f"c{i}" for i in range(1024)],
            "evaluation": [f"e{i}" for i in range(512)],
        }))
        (self.output / "document-hashes.json").write_text(
            (self.reference / "document-hashes.json").read_text())
        leakage = {
            "intersection_counts": {"training": 0, "gram": 0, "calibration": 0},
            "calibration_evaluation": 0,
            "unique_evaluation": 512,
            "eligible_source_documents": 2048,
        }
        (self.reference / "leakage-checks.json").write_text(json.dumps(leakage))
        (self.output / "leakage-checks.json").write_text(json.dumps(leakage))
        (self.output / "heads.npz").write_bytes(b"synthetic heads fingerprint")
        self.keys = [f"loss_{i}" for i in range(6)] + [closeout.REQUIRED_CONTROL]
        arrays = {key: np.zeros((512, 64), dtype=np.float32) for key in self.keys}
        np.savez(self.reference / "nll-arrays.npz", **arrays)
        np.savez(self.output / "nll-arrays.npz", **arrays)
        direct = {key: 0.0 for key in self.keys}
        (self.output / "parity.json").write_text(json.dumps({
            "direct": direct,
            "correction": {"replay_nested": 0.0, "replay_static": 0.0},
            "nll": {"replay_nested": 0.0, "replay_static": 0.0},
        }))
        self.digests = {name: hashlib.sha256((self.reference / name).read_bytes()).hexdigest()
                        for name in closeout.REFERENCE_SHA256}

    def tearDown(self):
        self.temp.cleanup()

    def verify(self):
        with patch.object(closeout, "REFERENCE_SHA256", self.digests):
            return closeout.verify(self.reference, self.output, self.supervisor_log)

    def test_progress_only_log_is_pending_without_credit(self):
        self.supervisor_log.write_text("START 13ab264\ncalibration 1024/1024\nevaluation 512/512\n")
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("pending", False))

    def test_failed_marker_with_traceback_is_failed_without_credit(self):
        self.supervisor_log.write_text(
            "START 13ab264\ncalibration 128/1024\nQ2 FAILED\n"
            "Traceback (most recent call last):\nTimeoutExpired: process timed out\n")
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("failed", False))

    def test_wrong_revision_is_failed_without_credit(self):
        self.supervisor_log.write_text("START deadbee\nQ2 COMPLETE\n")
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("failed", False))

    def test_embedded_terminal_token_is_not_a_marker(self):
        self.supervisor_log.write_text(
            "START 13ab264\nlog says Q2 COMPLETE inside a sentence\n")
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("pending", False))

    def test_contradictory_terminal_markers_are_failed_without_credit(self):
        self.supervisor_log.write_text(
            "START 13ab264\nQ2 COMPLETE\nQ2 FAILED\nTimeoutExpired\n")
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("failed", False))

    def test_success_checks_arrays_and_both_pairs(self):
        self.supervisor_log.write_text("START 13ab264\ncalibration 1024/1024\nQ2 COMPLETE\n")
        result = self.verify()
        self.assertEqual(result["status"], "pass")
        self.assertIn("not exported", result["scope"])
        self.assertEqual(len(result["direct_loss_max_abs"]), 7)
        self.assertEqual(result["heads_sha256_fingerprint"],
                         hashlib.sha256((self.output / "heads.npz").read_bytes()).hexdigest())

    def test_replay_evaluation_order_mismatch_is_rejected(self):
        replay_ids = json.loads((self.output / "document-hashes.json").read_text())
        replay_ids["evaluation"][0], replay_ids["evaluation"][1] = (
            replay_ids["evaluation"][1], replay_ids["evaluation"][0])
        (self.output / "document-hashes.json").write_text(json.dumps(replay_ids))
        self.supervisor_log.write_text("START 13ab264\nQ2 COMPLETE\n")
        with self.assertRaisesRegex(closeout.VerificationError, "ordered split"):
            self.verify()

    def test_replay_exclusion_mismatch_is_rejected(self):
        replay_leakage = json.loads((self.output / "leakage-checks.json").read_text())
        replay_leakage["intersection_counts"]["gram"] = 1
        (self.output / "leakage-checks.json").write_text(json.dumps(replay_leakage))
        self.supervisor_log.write_text("START 13ab264\nQ2 COMPLETE\n")
        with self.assertRaisesRegex(closeout.VerificationError, "exclusion checks"):
            self.verify()

    def test_missing_heads_is_rejected(self):
        (self.output / "heads.npz").unlink()
        self.supervisor_log.write_text("START 13ab264\nQ2 COMPLETE\n")
        with self.assertRaisesRegex(closeout.VerificationError, "heads fingerprint"):
            self.verify()

    def test_direct_array_mismatch_is_rejected(self):
        changed = np.ones((512, 64), dtype=np.float32)
        np.savez(self.output / "nll-arrays.npz", **{
            key: changed if key == closeout.REQUIRED_CONTROL else np.zeros((512, 64), dtype=np.float32)
            for key in self.keys
        })
        self.supervisor_log.write_text("START 13ab264\nQ2 COMPLETE\n")
        with self.assertRaisesRegex(closeout.VerificationError, "direct replay"):
            self.verify()

    def test_recorded_pair_failure_is_rejected(self):
        self.supervisor_log.write_text("START 13ab264\nQ2 COMPLETE\n")
        (self.output / "parity.json").write_text(json.dumps({
            "direct": {key: 0.0 for key in self.keys},
            "correction": {"replay_nested": closeout.CORRECTION_LIMIT + 1e-6,
                           "replay_static": 0.0},
            "nll": {"replay_nested": 0.0, "replay_static": 0.0},
        }))
        with self.assertRaisesRegex(closeout.VerificationError, "tolerance"):
            self.verify()


if __name__ == "__main__":
    unittest.main()

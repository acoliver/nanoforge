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
        self.temp = tempfile.TemporaryDirectory(dir="/Volumes/ext3/nanoforge-cache")
        self.root = Path(self.temp.name)
        self.reference, self.output = self.root / "reference", self.root / "output"
        self.reference.mkdir()
        self.output.mkdir()
        self.status = self.root / "supervisor.json"
        (self.reference / "document-hashes.json").write_text(json.dumps({
            "calibration": [f"c{i}" for i in range(1024)],
            "evaluation": [f"e{i}" for i in range(512)],
        }))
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
            return closeout.verify(self.reference, self.output, self.status)

    def test_absent_marker_is_pending_without_credit(self):
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("pending", False))

    def test_terminal_failure_is_failed_without_credit(self):
        self.status.write_text('{"status":"failed"}')
        result = self.verify()
        self.assertEqual((result["status"], result["credit"]), ("failed", False))

    def test_success_checks_arrays_and_both_pairs(self):
        self.status.write_text('{"status":"success"}')
        result = self.verify()
        self.assertEqual(result["status"], "pass")
        self.assertIn("not exported", result["scope"])
        self.assertEqual(len(result["direct_loss_max_abs"]), 7)

    def test_direct_array_mismatch_is_rejected(self):
        changed = np.ones((512, 64), dtype=np.float32)
        np.savez(self.output / "nll-arrays.npz", **{
            key: changed if key == closeout.REQUIRED_CONTROL else np.zeros((512, 64), dtype=np.float32)
            for key in self.keys
        })
        self.status.write_text('{"status":"success"}')
        with self.assertRaisesRegex(closeout.VerificationError, "direct replay"):
            self.verify()

    def test_recorded_pair_failure_is_rejected(self):
        self.status.write_text('{"status":"success"}')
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

"""Synthetic CLI integration checks for the fresh stride-four child."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SCRATCH = ROOT / ".scratch" / "test-tmp"
SCRATCH.mkdir(parents=True, exist_ok=True)


class StrideFourPairedCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.root = Path(self.temp.name)
        (self.root / "tools").mkdir()
        (self.root / "studies").mkdir()
        (self.root / "runs").mkdir()
        (self.root / "fake-pin").mkdir()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Fixture"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "fixture@example.invalid"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "--allow-empty", "-qm", "fixture base"], cwd=self.root, check=True)

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, phase, *, mode=None):
        script = TOOLS / "stride_four_paired.py"
        wrapper = self.root / "invoke.py"
        wrapper.write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(TOOLS)!r})\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "import stride_four_paired as driver\n"
            "import forge\n"
            "import stride_complete_corrected as base\n"
            "import stride_four_windowed as windowed\n"
            "import stride_timing_preflight as preflight\n"
            "import stride_timing_window as timing\n"
            "from pathlib import Path\n"
            f"driver.ROOT = Path({str(self.root)!r})\n"
            f"driver.CONTROL_DIR = Path({str(self.root / 'studies' / 'stride-four-paired')!r})\n"
            f"driver.CONTROL_PATH = driver.CONTROL_DIR / 'controls.json'\n"
            f"driver.RUN_DIR = Path({str(self.root / 'runs' / 'stride-four-paired')!r})\n"
            f"driver.PINNED = Path({str(self.root / 'fake-pin')!r})\n"
            "driver.validate_sources = lambda: {'gpt_blob': 'fixture', 'pinned_revision': 'pinned-fixture',\n"
            " 'driver_sha256': 'driver', 'base_harness_sha256': 'base', 'window_helper_sha256': 'window',\n"
            " 'timing_window_sha256': 'timing', 'timing_preflight_sha256': 'preflight'}\n"
            "base.one_seed = lambda seed, updates=64, validate=True: {'seed': seed, 'checks': {\n"
            " 'bypass_equal_native': True, 'causal_cuts': 14, 'supervised_labels': 512,\n"
            " 'all_candidate_gradients_finite_nonzero': True}, 'order': ['dense','stride4'],\n"
            " 'step_ns': {'dense': [100] * updates, 'stride4': [90] * updates},\n"
            " 'step_loss': {'dense': [1.0] * updates, 'stride4': [0.9] * updates},\n"
            " 'terminal_training_loss': {'dense': 1.0, 'stride4': 0.9},\n"
            " 'parameters': {'dense': 100, 'stride4': 120}, 'adam_state_elements': {'dense': 200, 'stride4': 240},\n"
            " 'parameter_bytes_fp32': {'dense': 400, 'stride4': 480},\n"
            " 'estimated_parameter_gradient_and_adam_bytes': {'dense': 1600, 'stride4': 1920}}\n"
            "windowed.dense_noise_control = lambda seed: {'seed': seed, 'left_mean_ns': 100,\n"
            " 'right_mean_ns': 102, 'difference_pct': -2.0}\n"
            "preflight.collect_snapshot = lambda: {'status': 'eligible', 'cpu_count': 10, 'load_1m': 1.0, 'process_count': 2}\n"
            "driver.collect_preflight = lambda: {'status': 'eligible', 'cpu_count': 10, 'load_1m': 1.0, 'process_count': 2}\n"
            "timing.collect_snapshot = lambda pid: {'injected': pid}\n"
            "driver.collect_snapshot = timing.collect_snapshot\n"
            "def window(run_seed, collect, pid):\n"
            "    before = collect()\n"
            "    result = run_seed()\n"
            "    after = collect()\n"
            "    assert before == after == {'injected': pid}\n"
            "    return result\n"
            "timing.run_seed_with_window = window\n"
            "driver.run_seed_with_window = window\n"
            + ("driver.collect_preflight = lambda: {'status': 'blocked', 'reason': 'own live scoring job detected (pid 12345)'}\n"
               if mode == "blocked" else "")
            + ("original_one_seed = base.one_seed\n"
               "def incomplete(seed, updates=64, validate=True):\n"
               "    result = original_one_seed(seed, updates, validate)\n"
               "    result['step_ns']['dense'].pop()\n"
               "    return result\n"
               "base.one_seed = incomplete\n" if mode == "incomplete" else "")
            + "sys.argv = ['stride_four_paired.py'] + " + repr(["--controls"] if phase == "controls" else []) + "\n"
            "driver.main()\n"
        )
        result = subprocess.run([sys.executable, str(wrapper)], cwd=self.root,
                                capture_output=True, text=True,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        return result

    def test_missing_destination_parent_is_rejected_without_work(self):
        (self.root / "studies").rmdir()
        result = self.run_cli("controls")
        self.assertEqual(result.returncode, 0, result.stderr)
        import forge
        self.assertEqual(forge.measurement_status(result.stdout), "controls-failed")
        self.assertFalse((self.root / "studies" / "stride-four-paired").exists())
        self.assertTrue((self.root / "runs/stride-four-paired/failure.json").is_file())

    def test_controls_destination_is_exclusive_and_stdout_uses_forge_parser(self):
        first = self.run_cli("controls")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout.count("\n"), 1)
        import forge
        self.assertEqual(forge.measurement_status(first.stdout), "complete")
        record = self.root / "studies" / "stride-four-paired" / "controls.json"
        self.assertTrue(record.is_file())
        second = self.run_cli("controls")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(forge.measurement_status(second.stdout), "controls-failed")
        self.assertTrue((self.root / "runs/stride-four-paired/failure.json").is_file())

    def test_measured_cli_uses_committed_control_record_and_window_in_separate_process(self):
        # A mocked Forge tree supplies a committed byte-identical record; production has no injected controls.
        record_dir = self.root / "studies" / "stride-four-paired"
        record_dir.mkdir()
        source = {"gpt_blob": "fixture", "pinned_revision": "pinned-fixture",
                  "driver_sha256": "driver", "base_harness_sha256": "base",
                  "window_helper_sha256": "window", "timing_window_sha256": "timing",
                  "timing_preflight_sha256": "preflight"}
        controls = {"controls_valid": True, "updates_per_dense_control_arm": 64,
                    "dense_dense": {"difference_pct": -2.0}, "source_revision": "a" * 40,
                    "source_checks": source}
        record_path = record_dir / "controls.json"
        record_path.write_text(json.dumps(controls, sort_keys=True, separators=(",", ":")) + "\n")
        # The driver is expected to use git show HEAD; use a local initialized repository with this record.
        subprocess.run(["git", "add", "studies/stride-four-paired/controls.json"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture controls"], cwd=self.root, check=True)
        result = self.run_cli("measure")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("\n"), 1)
        import forge
        failure = self.root / "runs/stride-four-paired/failure.json"
        report_bytes = (self.root / "runs/stride-four-paired/measurement.json").read_bytes()
        duplicate = self.run_cli("measure")
        self.assertEqual(forge.measurement_status(duplicate.stdout), "controls-failed")
        self.assertEqual((self.root / "runs/stride-four-paired/measurement.json").read_bytes(), report_bytes)
        details = failure.read_text() if failure.exists() else result.stderr
        self.assertEqual(forge.measurement_status(result.stdout), "complete", result.stdout + details)
        report = json.loads((self.root / "runs/stride-four-paired/measurement.json").read_text())
        self.assertEqual([r["seed"] for r in report["runs"]], [89201, 89202, 89203])
        self.assertTrue(all(len(r["step_ns"]["dense"]) == 64 for r in report["runs"]))

    def test_failed_or_noisy_controls_are_retained_and_emit_rejected_adapter(self):
        wrapper = self.root / "inject-failure.py"

        wrapper.write_text(
            f"import sys; sys.path.insert(0, {str(TOOLS)!r})\n"
            "import stride_four_paired as d, stride_complete_corrected as b, stride_four_windowed as w\n"
            f"from pathlib import Path; d.ROOT=Path({str(self.root)!r}); d.PINNED=Path({str(self.root / 'fake-pin')!r})\n"
            f"d.CONTROL_DIR=Path({str(self.root / 'studies' / 'stride-four-paired')!r}); d.CONTROL_PATH=d.CONTROL_DIR/'controls.json'\n"
            f"d.RUN_DIR=Path({str(self.root / 'runs' / 'stride-four-paired')!r})\n"
            "d.validate_sources=lambda: {'gpt_blob':'x','pinned_revision':'x'}\n"
            "b.one_seed=lambda seed, updates=64, validate=True: {'seed':seed,'checks':{},'step_ns':{},'step_loss':{},'terminal_training_loss':{},'parameters':{},'adam_state_elements':{},'parameter_bytes_fp32':{},'estimated_parameter_gradient_and_adam_bytes':{}}\n"
            "w.dense_noise_control=lambda seed: {'seed':seed,'left_mean_ns':100,'right_mean_ns':106,'difference_pct':-6.0}\n"
            "sys.argv=['stride_four_paired.py','--controls']; d.main()\n")
        result = subprocess.run([sys.executable, str(wrapper)], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        import forge
        self.assertEqual(forge.measurement_status(result.stdout), "controls-failed")
        retained = json.loads((self.root / "studies/stride-four-paired/controls.json").read_text())
        self.assertFalse(retained["controls_valid"])
        self.assertEqual(retained["dense_dense"]["difference_pct"], -6.0)


    def test_blocked_preflight_and_incomplete_pair_fail_closed(self):
        controls_dir = self.root / "studies" / "stride-four-paired"
        controls_dir.mkdir()
        source = {"gpt_blob": "fixture", "pinned_revision": "pinned-fixture",
                  "driver_sha256": "driver", "base_harness_sha256": "base",
                  "window_helper_sha256": "window", "timing_window_sha256": "timing",
                  "timing_preflight_sha256": "preflight"}
        record = {"controls_valid": True, "updates_per_dense_control_arm": 64,
                  "dense_dense": {"difference_pct": 0.5}, "source_revision": "a" * 40,
                  "source_checks": source}
        control_path = controls_dir / "controls.json"
        control_path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + chr(10))
        subprocess.run(["git", "add", "studies/stride-four-paired/controls.json"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture controls"], cwd=self.root, check=True)

        blocked = self.run_cli("measure", mode="blocked")
        import forge
        self.assertEqual(forge.measurement_status(blocked.stdout), "controls-failed")
        blocked_evidence = json.loads((self.root / "runs/stride-four-paired/failure.json").read_text())
        self.assertIn("own live scoring job", blocked_evidence["failure"])
        self.assertNotIn("12345", blocked_evidence["failure"])
        self.assertFalse((self.root / "runs/stride-four-paired/measurement.json").exists())

        shutil.rmtree(self.root / "runs/stride-four-paired")
        incomplete = self.run_cli("measure", mode="incomplete")
        self.assertEqual(forge.measurement_status(incomplete.stdout), "controls-failed")
        evidence = json.loads((self.root / "runs/stride-four-paired/failure.json").read_text())
        self.assertIn("incomplete dense timing", evidence["failure"])
        self.assertFalse((self.root / "runs/stride-four-paired/measurement.json").exists())

if __name__ == "__main__":
    unittest.main()

"""Light fixture tests for the one-shot CPU timing preflight."""

import unittest

from stride_timing_preflight import PreflightError, assess_snapshot


class StrideTimingPreflightTests(unittest.TestCase):
    def test_clean_snapshot_is_eligible(self):
        result = assess_snapshot("16", "load averages: 2.5 3.0 4.0", [
            "100 12.0 /usr/bin/WindowServer",
            "101 0.0 /usr/bin/terminal",
        ])
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["load_1m"], 2.5)

    def test_load_at_logical_cpu_count_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "not below 16"):
            assess_snapshot("16", "load averages: 16.0 8.0 4.0", [])

    def test_heavy_single_process_is_blocked_below_load_limit(self):
        with self.assertRaisesRegex(PreflightError, "80% CPU"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                            ["200 80.0 /usr/bin/python other-work"])

    def test_own_live_scoring_job_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "own live scoring job"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                            ["200 1.0 python /work/nf-stride-step/tools/stride_complete_corrected.py"])

    def test_active_timing_process_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "active timing conflict"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                            ["200 1.0 python /other-project/benchmark.py"])

    def test_uncertain_snapshots_fail_closed(self):
        for cpu, uptime, processes in (
                ("unknown", "load averages: 1.0", []),
                ("16", "uptime output changed", []),
                ("16", "load averages: 1.0", ["not a process row"])):
            with self.subTest(cpu=cpu, uptime=uptime), self.assertRaises(PreflightError):
                assess_snapshot(cpu, uptime, processes)


if __name__ == "__main__":
    unittest.main()

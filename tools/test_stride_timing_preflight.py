"""Light fixture tests for the one-shot CPU timing preflight."""

import unittest

from stride_timing_preflight import PreflightError, assess_snapshot


class StrideTimingPreflightTests(unittest.TestCase):
    def test_clean_snapshot_is_eligible(self):
        result = assess_snapshot("16", "load averages: 2.5 3.0 4.0", [
            "100 12.0 WindowServer /usr/bin/WindowServer",
            "101 0.0 terminal /usr/bin/terminal",
        ])
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(result["load_1m"], 2.5)

    def test_load_at_logical_cpu_count_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "not below 16"):
            assess_snapshot("16", "load averages: 16.0 8.0 4.0", [
                "100 0.0 terminal /usr/bin/terminal",
            ])

    def test_heavy_single_process_is_blocked_below_load_limit(self):
        with self.assertRaisesRegex(PreflightError, "80% CPU"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                            ["200 80.0 python /usr/bin/python other-work"])

    def test_own_live_scoring_job_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "own live scoring job"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                            ["200 1.0 python python /work/nf-stride-step/tools/stride_complete_corrected.py"])

    def test_active_timing_process_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "active timing conflict"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                            ["200 1.0 python python /other-project/benchmark.py"])

    def test_preflight_invocation_and_shell_text_are_not_timing_jobs(self):
        result = assess_snapshot("16", "load averages: 1.0 1.0 1.0", [
            "200 1.0 python python tools/stride_timing_preflight.py --json",
            "201 0.0 zsh /bin/zsh -c 'python tools/stride_timing_preflight.py --json'",
            "202 1.8 Spotify /Applications/Spotify.app/Contents/Frameworks/Spotify Helper.app/Contents/MacOS/Spotify Helper --type=utility",
            "203 0.0 python /usr/bin/python worker.py --label benchmark timing profiler",
        ])
        self.assertEqual(result["status"], "eligible")

    def test_unrelated_apostrophe_in_display_text_does_not_block(self):
        result = assess_snapshot("16", "load averages: 1.0 1.0 1.0", [
            "210 0.0 worker /usr/local/bin/worker owner's-notes",
        ])
        self.assertEqual(result["status"], "eligible")

    def test_relevant_ambiguous_and_nested_shell_commands_fail_closed(self):
        for command in (
                "/bin/zsh -c 'python /tmp/benchmark.py it's-running",
                "/bin/zsh -c 'python /tmp/benchmark.py && echo",
        ):
            with self.subTest(command=command), self.assertRaisesRegex(
                    PreflightError, "uncertain|active timing conflict"):
                assess_snapshot("16", "load averages: 1.0 1.0 1.0", [
                    f"211 0.0 zsh {command}",
                ])

    def test_shell_parent_running_real_benchmark_is_blocked(self):
        with self.assertRaisesRegex(PreflightError, "active timing conflict"):
            assess_snapshot("16", "load averages: 1.0 1.0 1.0", [
                "201 0.0 zsh /bin/zsh -c 'python /tmp/benchmark.py --case timing'",
            ])

    def test_live_forge_and_score_processes_are_blocked(self):
        for command in (
                "python /work/nf-stride-step/forge.py loop --run",
                "python /work/nf-stride-step/tools/stride_complete_corrected.py"):
            with self.assertRaisesRegex(PreflightError, "own live scoring job"):
                assess_snapshot("16", "load averages: 1.0 1.0 1.0", [f"200 1.0 python {command}"])

    def test_any_process_at_threshold_is_blocked(self):
        for cpu in (80.0, 99.0, 800.0):
            with self.assertRaisesRegex(PreflightError, "threshold 80%"):
                assess_snapshot("16", "load averages: 1.0 1.0 1.0",
                                [f"200 {cpu} Spotify /Applications/Spotify Helper"])

    def test_uncertain_snapshots_fail_closed(self):
        for cpu, uptime, processes in (
                ("unknown", "load averages: 1.0", []),
                ("16", "uptime output changed", []),
                ("16", "load averages: 1.0", []),
                ("16", "load averages: 1.0", ["   "]),
                ("16", "load averages: 1.0", ["not a process row"])):
            with self.subTest(cpu=cpu, uptime=uptime), self.assertRaises(PreflightError):
                assess_snapshot(cpu, uptime, processes)


if __name__ == "__main__":
    unittest.main()

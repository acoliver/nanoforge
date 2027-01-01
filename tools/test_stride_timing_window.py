"""Injected process fixtures for the stride timing-window control."""

import unittest

from stride_timing_preflight import PreflightError
from stride_timing_window import (
    Snapshot, assess_window, parse_cpu_time,
    parse_window_snapshot, run_seed_with_window,
)


class StrideTimingWindowTests(unittest.TestCase):
    def snap(self, at, process_rows):
        return parse_window_snapshot(at, "16", "load averages: 1.0 1.0 1.0",
                                     process_rows, self_pid=500)

    def test_process_cpu_time_parser(self):
        self.assertEqual(parse_cpu_time("01:02"), 62)
        self.assertEqual(parse_cpu_time("02:03:04"), 7384)
        self.assertEqual(parse_cpu_time("1-02:03:04"), 93784)

    def test_launch_context_self_is_not_mistaken_for_competitor(self):
        before = self.snap(10, [
            "500 0.0 00:00 python python /repo/nf-stride-step/tools/stride_complete_corrected.py",
            "501 1.0 00:10 WindowServer /usr/bin/WindowServer",
        ])
        after = self.snap(20, [
            "500 99.0 00:09 python python /repo/nf-stride-step/tools/stride_complete_corrected.py",
            "501 1.0 00:10 WindowServer /usr/bin/WindowServer",
        ])
        self.assertEqual(assess_window(before, after, self_pid=500)["status"], "clean")

    def test_competing_workload_started_inside_window_is_blocked(self):
        before = self.snap(10, [
            "501 1.0 00:10 WindowServer /usr/bin/WindowServer",
            "777 0.0 00:00 python /other/project/train.py",
        ])
        after = self.snap(20, [
            "501 1.0 00:10 WindowServer /usr/bin/WindowServer",
            "777 1.0 00:09 python /other/project/train.py",
        ])
        with self.assertRaisesRegex(PreflightError, "competing workload"):
            assess_window(before, after, self_pid=500)

        before = self.snap(10, ["501 1.0 00:10 WindowServer /usr/bin/WindowServer"])
        after = self.snap(20, [
            "501 1.0 00:10 WindowServer /usr/bin/WindowServer",
            "778 1.0 00:09 python /other/project/new-worker",
        ])
        with self.assertRaisesRegex(PreflightError, "competing workload"):
            assess_window(before, after, self_pid=500)

    def test_sampling_wraps_seed_without_charging_timed_steps(self):
        events = []
        snapshots = iter([
            self.snap(1, ["501 1.0 00:10 WindowServer /usr/bin/WindowServer"]),
            self.snap(2, ["501 1.0 00:10 WindowServer /usr/bin/WindowServer"]),
        ])

        def collect():
            events.append("snapshot")
            return next(snapshots)

        def run():
            events.append("seed")
            return 42

        self.assertEqual(run_seed_with_window(run, collect, 500), 42)
        self.assertEqual(events, ["snapshot", "seed", "snapshot"])

    def test_missing_snapshot_fails_closed(self):
        with self.assertRaisesRegex(PreflightError, "before-seed"):
            run_seed_with_window(lambda: 1, lambda: None, 500)
        samples = iter([self.snap(1, ["501 1.0 00:10 WindowServer /usr/bin/WindowServer"]), None])
        with self.assertRaisesRegex(PreflightError, "after-seed"):
            run_seed_with_window(lambda: 1, lambda: next(samples), 500)

    def test_uncertain_or_missing_process_data_fails_closed(self):
        with self.assertRaises(PreflightError):
            parse_window_snapshot(1, "16", "load averages: 1.0", [], 500)
        before = Snapshot(1, 16, "load averages: 1.0", {})
        with self.assertRaisesRegex(PreflightError, "missing measurement-window snapshot"):
            assess_window(before, None, 500)


if __name__ == "__main__":
    unittest.main()

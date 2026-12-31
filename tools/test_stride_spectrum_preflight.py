"""Regression tests for dimension-aware stride-spectrum control validation."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from stride_spectrum_preflight import check_wrong_cap_control, expected_residual_fraction
from stride_spectrum import build_target, reconstruction_error


class StrideSpectrumPreflightTests(unittest.TestCase):
    def check_generated_control(self, groups, width, high_count, rank):
        target, singular = build_target(groups, width, high_count, 1.0, 0.5, 990731)
        observed = reconstruction_error(target, singular, min(9 * rank, width))
        expected = check_wrong_cap_control(width, rank, high_count, 1.0, 0.5, observed)
        self.assertAlmostEqual(observed, expected, delta=1e-12)
        return expected

    def test_pilot_width_cap_reaches_all_modes(self):
        self.assertEqual(self.check_generated_control(3, 9, 8, 1), 0.0)

    def test_target_width_cap_leaves_low_band_residual(self):
        # rank 32 reproduces the failed study's 9r=288 cap at width 384.
        expected = self.check_generated_control(128, 384, 256, 32)
        self.assertAlmostEqual(expected, 1 / 12, delta=1e-12)
        self.assertEqual(min(9 * 32, 384), 288)

    def test_exact_width_boundary_has_zero_residual(self):
        self.assertEqual(expected_residual_fraction(10, 2, 3, 1.0, 0.5), 0.0)

    def test_partial_high_band_boundary_has_expected_nonzero_residual(self):
        expected = self.check_generated_control(4, 10, 3, 1)
        self.assertAlmostEqual(expected, 1 / 19, delta=1e-12)

    def test_rejects_wrong_observed_control_value(self):
        with self.assertRaisesRegex(ValueError, "residual mismatch"):
            check_wrong_cap_control(384, 32, 256, 1.0, 0.5, 0.0)
    def test_cli_reports_scope_limit_and_both_dimensions(self):
        script = Path(__file__).with_name("stride_spectrum_preflight.py")
        result = subprocess.run([sys.executable, str(script)], check=True,
                                capture_output=True, text=True)
        report = json.loads(result.stdout)
        self.assertIn("not checkpoint or decoder evidence", report["scope"])
        self.assertEqual([item["width"] for item in report["dimensions"]], [9, 384])
        self.assertEqual([item["observed_wrong_cap_residual_fraction"]
                          for item in report["dimensions"]], [0.0, 1 / 12])


    def test_rejects_invalid_dimensions_and_empty_spectrum(self):
        for args in ((0, 1, 1, 1.0, 0.5), (10, -1, 3, 1.0, 0.5),
                     (10, 1, 0, 1.0, 0.5), (10, 1, 10, 1.0, 0.5),
                     (10, 1, 3, 0.0, 0.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                expected_residual_fraction(*args)

    def test_rejects_nonfinite_observation(self):
        with self.assertRaisesRegex(ValueError, "residual mismatch"):
            check_wrong_cap_control(9, 1, 8, 1.0, 0.5, math.nan)


if __name__ == "__main__":
    unittest.main()

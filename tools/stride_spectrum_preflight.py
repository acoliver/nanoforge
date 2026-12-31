"""Dimension-aware preflight for the synthetic stride-spectrum bad-cap control."""
import argparse
import json
import math

from stride_spectrum import metrics


def expected_residual_fraction(width, rank, high_count, high_value, low_value):
    if width <= 0 or rank < 0 or not 0 < high_count < width:
        raise ValueError("Require positive width, nonnegative rank, and two nonempty bands")
    if not all(math.isfinite(value) and value >= 0 for value in (high_value, low_value)):
        raise ValueError("Spectral values must be finite and nonnegative")
    total = high_count * high_value ** 2 + (width - high_count) * low_value ** 2
    if total == 0:
        raise ValueError("Spectrum must have positive energy")

    retained = min(9 * rank, width)
    omitted_high = max(0, high_count - retained)
    retained_low = max(0, retained - high_count)
    omitted_low = width - high_count - retained_low
    residual = omitted_high * high_value ** 2 + omitted_low * low_value ** 2
    return residual / total


def check_wrong_cap_control(width, rank, high_count, high_value, low_value,
                            observed_residual, tolerance=1e-12):
    expected = expected_residual_fraction(width, rank, high_count, high_value, low_value)
    if not math.isfinite(observed_residual) or abs(observed_residual - expected) > tolerance:
        raise ValueError(
            f"wrong-9r residual mismatch at width {width}: "
            f"expected {expected:.17g}, observed {observed_residual:.17g}")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, action="append", dest="widths",
                        help="target width; repeat to check multiple dimensions")
    args = parser.parse_args()
    widths = args.widths or [9, 384]
    results = []
    for width in widths:
        if width < 2:
            raise ValueError("Preflight widths must contain both spectral bands")
        rank = 1 if width == 9 else 32
        high_count = min(256, width - 1)
        expected = expected_residual_fraction(width, rank, high_count, 1.0, 0.5)
        groups = (width + 2) // 3
        actual_rank = rank * 8
        actual = metrics(groups, width, high_count, 1.0, 0.5, 990731, actual_rank,
                         min(actual_rank + 1, width))
        observed = check_wrong_cap_control(width, rank, high_count, 1.0, 0.5,
                                           actual["wrong_9r_error_fraction"])
        results.append({"width": width, "rank": rank, "high_count": high_count,
                        "wrong_cap": min(9 * rank, width),
                        "expected_wrong_cap_residual_fraction": expected,
                        "observed_wrong_cap_residual_fraction": observed,
                        "control_valid": True})
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "scope": "stipulated two-band synthetic spectrum only; not checkpoint or decoder evidence",
                      "dimensions": results}, sort_keys=True))


if __name__ == "__main__":
    main()

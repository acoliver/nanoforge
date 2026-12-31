"""Bounded synthetic centered-spectrum reconstruction experiment; no model or training."""
import json
import math
import random
import sys


def build_target(groups, width, high_count, high_value, low_value, seed):
    if groups * 3 < width or not 0 < high_count < width:
        raise ValueError("Need enough centered group contrasts and two nonempty spectral bands")
    rng = random.Random(seed)
    modes = list(range(width))
    rng.shuffle(modes)
    contrasts = ((1 / math.sqrt(2), -1 / math.sqrt(2), 0, 0),
                 (1 / math.sqrt(6), 1 / math.sqrt(6), -2 / math.sqrt(6), 0),
                 (1 / math.sqrt(12), 1 / math.sqrt(12), 1 / math.sqrt(12), -3 / math.sqrt(12)))
    target = [[0.0] * width for _ in range(groups * 4)]
    singular = [low_value] * width
    for mode, coordinate in enumerate(modes):
        group, contrast = divmod(mode, 3)
        value = high_value if mode < high_count else low_value
        singular[coordinate] = value
        for row, coefficient in enumerate(contrasts[contrast]):
            target[group * 4 + row][coordinate] = coefficient * value
    return target, singular


def reconstruction_error(target, singular, rank):
    selected = set(sorted(range(len(singular)), key=lambda i: singular[i], reverse=True)[:rank])
    total = 0.0
    residual = 0.0
    for row in target:
        for coordinate, value in enumerate(row):
            square = value * value
            total += square
            if coordinate not in selected:
                residual += square
    return residual / total if total else 0.0


def metrics(groups, width, high_count, high_value, low_value, seed, keep_a, keep_b):
    target, singular = build_target(groups, width, high_count, high_value, low_value, seed)
    max_mean = max(abs(sum(target[g * 4 + row][c] for row in range(4)))
                   for g in range(groups) for c in range(width))
    error_a = reconstruction_error(target, singular, keep_a)
    error_b = reconstruction_error(target, singular, keep_b)
    wrong_9r = reconstruction_error(target, singular, min(9 * (keep_a // 8), width))
    bypass = reconstruction_error(target, singular, width)
    return {"rank_a_error_fraction": error_a, "rank_b_error_fraction": error_b,
            "gap": error_a - error_b, "wrong_9r_error_fraction": wrong_9r,
            "full_rank_bypass_error_fraction": bypass,
            "max_group_mean_abs": max_mean, "groups": groups, "width": width,
            "synthetic_seed": seed}


def pilot():
    result = metrics(3, 9, 8, 1.0, 0.5, 990731, 8, 9)
    assert abs(result["rank_a_error_fraction"] - 1 / 33) < 1e-12
    assert result["rank_b_error_fraction"] == 0.0
    assert abs(result["max_group_mean_abs"]) < 1e-12
    assert result["wrong_9r_error_fraction"] == 0.0
    assert result["full_rank_bypass_error_fraction"] == 0.0
    assert result["gap"] > 0
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "pilot_centered_rank_gap", "value": result["gap"],
                                      "unit": "fraction"}}))


def main():
    if sys.argv[1:] == ["--pilot"]:
        pilot()
        return
    if sys.argv[1:] != ["--measure"]:
        raise SystemExit("usage: stride_spectrum.py --pilot | --measure")
    result = metrics(144, 384, 256, 1.0, 0.5, 6031, 256, 384)
    controls = (abs(result["max_group_mean_abs"]) < 1e-12
                and abs(result["rank_a_error_fraction"] - 1 / 9) < 1e-12
                and result["rank_b_error_fraction"] == 0.0
                and result["full_rank_bypass_error_fraction"] == 0.0
                and result["wrong_9r_error_fraction"] == 0.0
                and result["gap"] > 0)
    print(json.dumps({"status": "ok", "controls_valid": controls,
                      "measurement": {"metric": "rank32_minus_rank48_error_fraction",
                                      "value": result["gap"], "unit": "fraction"}}))
    if not controls:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

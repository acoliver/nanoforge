#!/usr/bin/env python3
"""Positive-epsilon Decimal and pinned CPU FP32 checks for AdamW margin bounds."""
from decimal import Decimal, getcontext
import json
import sys

getcontext().prec = 80
D = Decimal
EPS = D("1e-8")
DELTA = D("1e-8")
LR = D("0.003")


def direction(g, eps):
    if eps <= 0:
        raise ValueError("AdamW epsilon must be positive")
    return g / (abs(g) + eps)


def difference(g1, g2, eps):
    return abs(LR * (direction(g1, eps) - direction(g2, eps)))


def bound(minimum, eps, delta):
    if eps <= 0:
        raise ValueError("AdamW epsilon must be positive")
    return LR * eps * delta / (eps + minimum) ** 2


def main():
    # Equal-gradient and zero-to-epsilon are explicit positive-epsilon controls.
    assert difference(EPS, EPS, EPS) == 0
    zero_to_eps = difference(D(0), EPS, EPS)
    assert zero_to_eps > 0
    assert bound(D(0), EPS, EPS) >= zero_to_eps
    try:
        direction(D(1), D(0))
    except ValueError:
        domain_rejected = True
    else:
        domain_rejected = False
    assert domain_rejected

    low = bound(EPS, EPS, DELTA)
    high = bound(9 * EPS, EPS, DELTA)
    ratio = low / high
    assert ratio == D(25)

    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    f32_eps = torch.finfo(torch.float32).eps
    for multiple in (1, 9):
        # Same-sign gradients with fixed difference, at the two tested margins.
        g1 = D(multiple) * EPS
        g2 = g1 + DELTA
        ga = torch.tensor([float(g1)], dtype=torch.float32)
        gb = torch.tensor([float(g2)], dtype=torch.float32)
        p1 = torch.tensor([1.0], dtype=torch.float32)
        p2 = p1.clone()
        p1.addcdiv_(ga, ga.abs() + float(EPS), value=-float(LR))
        p2.addcdiv_(gb, gb.abs() + float(EPS), value=-float(LR))
        observed = float((p1 - p2).abs().item())
        exact = difference(g1, g2, EPS)
        rounding_budget = 16 * float(f32_eps) * max(float(LR), float(exact))
        if abs(observed - float(exact)) > rounding_budget:
            raise AssertionError("pinned FP32 scalar discrepancy exceeded rounding budget")
        rows.append({"margin_over_eps": multiple,
                     "exact_scalar_difference": str(exact),
                     "conditional_bound": str(bound(g1, EPS, DELTA)),
                     "pinned_fp32_difference": observed,
                     "rounding_budget": rounding_budget})

    detail = {"decimal_precision": getcontext().prec,
              "epsilon": str(EPS), "delta": str(DELTA), "learning_rate": str(LR),
              "bound_ratio_eps_to_9eps": str(ratio),
              "zero_to_epsilon_difference": str(zero_to_eps),
              "zero_epsilon_domain_rejected": domain_rejected,
              "backend": "torch " + torch.__version__ + " CPU float32", "rows": rows}
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "conditional_bound_reduction_ratio",
                                      "value": float(ratio), "unit": "ratio"}}, sort_keys=True))
    print(json.dumps(detail, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()

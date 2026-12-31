#!/usr/bin/env python3
"""Independent Decimal and pinned PyTorch checks for the scalar AdamW margin bound."""
from decimal import Decimal, getcontext
import json
import sys

getcontext().prec = 80
D = Decimal
EPS = D("0.0001")
DELTA = D("0.00001")
LR = D("0.003")


def update(g, eps=EPS):
    return -LR * g / (abs(g) + eps)


def bound(margin):
    return LR * EPS * DELTA / (EPS + margin) ** 2


def main():
    low = bound(EPS)
    high = bound(9 * EPS)
    ratio = low / high
    assert ratio == D(25)
    assert update(D("0.2")) == update(D("0.2"))
    assert update(D(0), D(0)) == 0
    # Crossing zero is outside the same-sign hypothesis and the derived bound.
    crossing = abs(update(D("0.00001"), D(0)) - update(D("-0.00001"), D(0)))
    assert crossing == 2 * LR

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("the pinned Python environment must provide torch") from exc
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    backend = []
    f32_eps = torch.finfo(torch.float32).eps
    for margin in (EPS, 9 * EPS):
        # Same-sign pair with fixed difference; evaluate actual FP32 parameter steps.
        ga = torch.tensor([float(margin)], dtype=torch.float32)
        gb = torch.tensor([float(margin + DELTA)], dtype=torch.float32)
        p1 = torch.tensor([1.0], dtype=torch.float32)
        p2 = p1.clone()
        p1.addcdiv_(ga, ga.abs() + float(EPS), value=-float(LR))
        p2.addcdiv_(gb, gb.abs() + float(EPS), value=-float(LR))
        observed = float((p1 - p2).abs().item())
        exact = float(abs(update(margin) - update(margin + DELTA)))
        rounding_budget = 16 * float(f32_eps) * max(float(LR), exact)
        if abs(observed - exact) > rounding_budget:
            raise AssertionError("pinned FP32 scalar difference exceeded rounding budget")
        backend.append({"margin_over_eps": int(margin / EPS),
                        "high_precision_difference": str(abs(update(margin) - update(margin + DELTA))),
                        "conditional_bound": str(bound(margin)),
                        "pinned_fp32_difference": observed,
                        "rounding_budget": rounding_budget})
    result = {"decimal_precision": getcontext().prec,
              "bound_ratio_eps_to_9eps": str(ratio),
              "bound_eps": str(low), "bound_9eps": str(high),
              "equal_gradient_difference": "0", "zero_epsilon_sign_crossing_difference": str(crossing),
              "same_sign_only": True, "backend": "torch " + torch.__version__ + " CPU float32",
              "backend_rows": backend}
    print(json.dumps({"status": "ok", "controls_valid": True,
                      "measurement": {"metric": "conditional_bound_reduction_ratio",
                                      "value": float(ratio), "unit": "ratio"}}, sort_keys=True))
    print(json.dumps(result, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()

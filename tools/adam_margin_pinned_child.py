#!/usr/bin/env python3
"""Cancellation-free AdamW scalar checks and gated pinned-tensor applicability screen."""
from copy import deepcopy
from decimal import Decimal, getcontext
import json
import os
import sys

sys.stdout = sys.stderr

from pin import pin

pin("/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned")
import torch
from nanochat.gpt import GPT, GPTConfig
from head_tail import ids_for, streamed

getcontext().prec = 80
D = Decimal
EPS = D("1e-8")
LR = D("0.003")
DELTA_BOUND = D("1e-6")
SEEDS = (76200,) if os.environ.get("ADAM_PILOT") == "1" else (76201, 76202, 76203)
WIDTHS = (64, 257)
TARGET = "value_embeds.0.weight"


def exact_update(gradient, epsilon):
    if epsilon <= 0:
        raise ValueError("AdamW epsilon must be positive")
    return -LR * gradient / (abs(gradient) + epsilon)


def scalar_controls():
    try:
        exact_update(D("0"), D("0"))
    except ValueError:
        pass
    else:
        raise AssertionError("zero-epsilon domain guard failed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if exact_update(EPS, EPS) - exact_update(EPS, EPS) != 0:
        raise AssertionError("equal-gradient Decimal control failed")
    f32_eps = torch.finfo(torch.float32).eps
    rows = []
    direct_errors = []
    near_unit_errors = []
    for multiple in (1, 9):
        epsilon = D(multiple) * EPS
        gradient = epsilon
        exact = exact_update(gradient, epsilon)
        parameter = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
        optimizer = torch.optim.AdamW([parameter], lr=float(LR), betas=(0.0, 0.0),
                                      eps=float(epsilon), weight_decay=0.0, foreach=False)
        parameter.grad = torch.tensor([float(gradient)], dtype=torch.float32)
        optimizer.step()
        direct = float(parameter.item())
        direct_error = abs(direct - float(exact))
        rounding_budget = 16 * f32_eps * max(float(LR), abs(float(exact)))
        if direct_error > rounding_budget:
            raise AssertionError(f"direct zero-origin backend failed at {multiple}eps")

        left = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        right = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        left_opt = torch.optim.AdamW([left], lr=float(LR), betas=(0.0, 0.0),
                                     eps=float(epsilon), weight_decay=0.0, foreach=False)
        right_opt = torch.optim.AdamW([right], lr=float(LR), betas=(0.0, 0.0),
                                      eps=float(epsilon), weight_decay=0.0, foreach=False)
        left.grad = torch.tensor([float(gradient)], dtype=torch.float32)
        right.grad = torch.tensor([float(gradient + EPS)], dtype=torch.float32)
        left_opt.step()
        right_opt.step()
        exact_pair = abs(exact_update(gradient, epsilon) - exact_update(gradient + EPS, epsilon))
        near_unit = float((left - right).abs().item())
        near_unit_error = abs(near_unit - float(exact_pair))
        direct_errors.append(direct_error)
        near_unit_errors.append(near_unit_error)
        rows.append({
            "epsilon_multiple": multiple,
            "initial_parameter": 0.0,
            "exact_update": str(exact),
            "backend_update_direct": direct,
            "direct_update_error": direct_error,
            "rounding_budget": rounding_budget,
            "near_unit_exact_pair_difference": str(exact_pair),
            "near_unit_backend_difference": near_unit,
            "near_unit_subtraction_error": near_unit_error,
        })
    if not any(near > direct for near, direct in zip(near_unit_errors, direct_errors, strict=True)):
        raise AssertionError("near-unit subtraction negative control did not lose precision")
    return rows


def model_for(seed):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(sequence_len=16, n_layer=3, n_head=2, n_kv_head=1,
                          n_embd=64, vocab_size=257))
    model.init_weights()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, .04)
            block.mlp.c_proj.weight.normal_(0, .04)
        model.smear_lambda.fill_(.25)
    return model


def adamw_group(optimizer, parameter):
    for group in optimizer.param_groups:
        if group["kind"] == "adamw" and any(parameter is p for p in group["params"]):
            return group
    raise AssertionError("target parameter is not managed by AdamW")


def coverage_pass():
    rows = []
    cases = []
    for seed in SEEDS:
        base = model_for(seed)
        x, y = ids_for(seed + 19000, 1)
        with torch.no_grad():
            dense_loss = base(x, y)
            repeat_loss = base(x, y)
        if float((dense_loss - repeat_loss).abs()) != 0:
            raise AssertionError("dense repeat control failed")
        for width in WIDTHS:
            full_tile_loss = streamed(base, x, y, 257)
            if abs(float((full_tile_loss - dense_loss).abs())) > 2e-6:
                raise AssertionError("full-tile bypass control failed")
            left = base
            right = deepcopy(base)
            left_opt, right_opt = left.setup_optimizer(), right.setup_optimizer()
            target = dict(left.named_parameters())[TARGET]
            group = adamw_group(left_opt, target)
            left_loss = left(x, y)
            right_loss = streamed(right, x, y, width)
            left_loss.backward()
            right_loss.backward()
            ga = dict(left.named_parameters())[TARGET].grad.detach().clone()
            gb = dict(right.named_parameters())[TARGET].grad.detach().clone()
            if not (torch.isfinite(ga).all() and torch.isfinite(gb).all()):
                raise AssertionError("nonfinite target gradients")
            same_sign = (ga * gb) > 0
            margin = torch.minimum(ga.abs(), gb.abs())
            delta = (ga - gb).abs()
            eligible = same_sign & (margin >= 9 * group["eps"]) & (delta <= float(DELTA_BOUND))
            fraction = float(eligible.sum()) / eligible.numel()
            rows.append({"seed": seed, "tile_width": width,
                         "covered": int(eligible.sum()), "total": eligible.numel(),
                         "coverage_fraction": fraction,
                         "gradient_delta_bound": float(DELTA_BOUND),
                         "margin": 9 * group["eps"], "adamw_epsilon": group["eps"]})
            cases.append((seed, width, left, right, left_opt, right_opt, ga, gb, eligible, group))

    print(json.dumps({"coverage_gate": rows}, sort_keys=True), file=sys.stderr, flush=True)
    if any(row["coverage_fraction"] < 0.80 for row in rows):
        return {"coverage": rows, "updates_inspected": False, "applicability_pass": False}

    injected_model = model_for(SEEDS[0] + 1)
    injected_optimizer = injected_model.setup_optimizer()
    injected_target = dict(injected_model.named_parameters())[TARGET]
    for parameter in injected_model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    before = injected_target.detach().clone()
    injected_target.grad[0, 0] = 1.0
    injected_optimizer.step()
    injected_change = float((injected_target - before).abs().max())
    if injected_change <= 0 or not torch.isfinite(injected_target).all():
        raise AssertionError("injected-gradient control failed after coverage gate")

    measurements = []
    for seed, width, left, right, left_opt, right_opt, ga, gb, eligible, group in cases:
        left_opt.step()
        right_opt.step()
        pa = dict(left.named_parameters())[TARGET]
        pb = dict(right.named_parameters())[TARGET]
        update_delta = (pa - pb).abs()
        eps = group["eps"]
        bounds = group["lr"] * eps * (ga - gb).abs() / (eps + torch.minimum(ga.abs(), gb.abs())).square()
        observed = float(update_delta[eligible].max())
        maximum_bound = float(bounds[eligible].max())
        excess = float((update_delta[eligible] - bounds[eligible]).max())
        measurements.append({"seed": seed, "tile_width": width,
                             "covered_update_difference_max": observed,
                             "fixed_delta_bound_max": maximum_bound,
                             "covered_bound_excess_max": excess,
                             "whole_tensor_update_max_uncertified": float(update_delta.max())})
    return {"coverage": rows, "updates_inspected": True,
            "applicability_pass": True, "updates": measurements}


def main():
    scalar = scalar_controls()
    real = coverage_pass()
    detail = {"decimal_precision": getcontext().prec, "scalar_rows": scalar, "real": real,
              "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads()}
    controls_valid = bool(real["applicability_pass"])
    primary = max(row["direct_update_error"] for row in scalar)
    print(json.dumps({"status": "ok", "controls_valid": controls_valid,
                      "measurement": {"metric": "direct_zero_origin_backend_update_error",
                                      "value": primary, "unit": "parameter"}}, sort_keys=True),
          file=sys.__stdout__)
    print(json.dumps(detail, sort_keys=True, allow_nan=False), file=sys.stderr)


if __name__ == "__main__":
    main()

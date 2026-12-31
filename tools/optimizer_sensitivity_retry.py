"""One-update AdamW sensitivity check for the pinned tiled-head path."""
import copy
import json
import sys

from pin import pin
pin(sys.argv[1])
import torch
from nanochat.gpt import GPT, GPTConfig
from head_tail import streamed, ids_for

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def max_parameter_difference(left, right, name):
    a = dict(left.named_parameters())[name]
    b = dict(right.named_parameters())[name]
    return float((a - b).abs().max())


def adamw_group(optimizer, parameter):
    for group in optimizer.param_groups:
        if group["kind"] == "adamw" and any(parameter is p for p in group["params"]):
            return group
    raise AssertionError("target parameter is not managed by AdamW")


def prepare(seed):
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


def main():
    seed = 3121
    name = "value_embeds.0.weight"
    rows = []
    for width in (64, 257):
        dense = prepare(seed)
        tiled = copy.deepcopy(dense)
        dense_opt, tiled_opt = dense.setup_optimizer(), tiled.setup_optimizer()
        group = adamw_group(dense_opt, dict(dense.named_parameters())[name])
        x, y = ids_for(seed + 19000, 1)
        assert {0, 63, 64, 255, 256} <= set(y[y >= 0].tolist())
        with torch.no_grad():
            dense_loss = dense(x, y)
            repeat_loss = dense(x, y)
            omission_gap = float((streamed(dense, x, y, width, omitted=129) - dense_loss).abs())
        if float((repeat_loss - dense_loss).abs()) != 0:
            raise AssertionError("dense no-op control failed")
        if omission_gap <= .001:
            raise AssertionError(f"omission control failed: {omission_gap}")
        tiled_loss = streamed(tiled, x, y, width)
        dense_loss.backward()
        tiled_loss.backward()
        dense_grad = dict(dense.named_parameters())[name].grad.detach().clone()
        tiled_grad = dict(tiled.named_parameters())[name].grad.detach().clone()
        delta = tiled_grad - dense_grad
        if not torch.isfinite(delta).all():
            raise AssertionError("nonfinite gradient discrepancy")
        eps = group["eps"]
        lr = group["lr"]
        same_sign = dense_grad * tiled_grad >= 0
        margin = torch.minimum(dense_grad.abs(), tiled_grad.abs())
        conditioned = same_sign & (margin > 0)
        bound = torch.zeros_like(delta)
        bound[conditioned] = lr * eps * delta[conditioned].abs() / (eps + margin[conditioned]).square()
        no_bound = int((~conditioned).sum())
        dense_opt.step()
        tiled_opt.step()
        update_delta = (dict(dense.named_parameters())[name] -
                        dict(tiled.named_parameters())[name]).abs()
        update_difference = float(update_delta.max())
        conditioned_observed = float(update_delta[conditioned].max()) if conditioned.any() else 0.0
        bound_excess = float((update_delta[conditioned] - bound[conditioned]).max()) if conditioned.any() else 0.0
        rows.append(dict(
            tile=width,
            loss_difference=abs(float(dense_loss.detach() - tiled_loss.detach())),
            target_gradient_max_difference=float(delta.abs().max()),
            target_update_max_difference=update_difference,
            conditioned_coordinate_bound_max=float(bound.max()),
            coordinates_without_same_sign_positive_margin=no_bound,
            adamw_lr=lr,
            adamw_eps=eps,
            omission_gap=omission_gap,
            dense_repeat=0.0,
            conditioned_actual_max=conditioned_observed,
            conditioned_bound_excess_max=bound_excess,
            finite=bool(torch.isfinite(dense_grad).all() and torch.isfinite(tiled_grad).all()
                        and torch.isfinite(dict(dense.named_parameters())[name]).all()
                        and torch.isfinite(dict(tiled.named_parameters())[name]).all()),
        ))
        if update_difference > .0002 or not rows[-1]["finite"]:
            break
    positive = prepare(seed)
    positive_control = copy.deepcopy(positive)
    positive_opt, positive_control_opt = positive.setup_optimizer(), positive_control.setup_optimizer()
    parameter = dict(positive.named_parameters())[name]
    control_parameter = dict(positive_control.named_parameters())[name]
    for model in (positive, positive_control):
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
    parameter.grad[0, 0] = 1e-4
    control_parameter.grad[0, 0] = 0
    positive_control_opt.step()
    positive_opt.step()
    positive_delta = max_parameter_difference(positive, positive_control, name)
    if not positive_delta > 0:
        raise AssertionError("known-positive gradient control did not move the parameter")
    print(json.dumps(dict(torch=torch.__version__, device="cpu", threads=torch.get_num_threads(),
                          seed=seed, rows=rows, known_positive_update=positive_delta),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

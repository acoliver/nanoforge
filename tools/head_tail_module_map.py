"""Prospective, hard-stop CPU durability check for tiled full-support head loss."""
import copy
import json
import sys
from pathlib import Path

import torch

from pin import pin


class HeadInput(Exception):
    pass


def group_for(optimizer, parameter):
    matches = [group for group in optimizer.param_groups
               if any(candidate is parameter for candidate in group['params'])]
    if len(matches) != 1:
        raise AssertionError(f'parameter belongs to {len(matches)} optimizer groups')
    return matches[0]


def tile_loss(model, ids, labels, size, omitted=None):
    def take_input(module, args):
        raise HeadInput(args[0])

    hook = model.lm_head.register_forward_pre_hook(take_input)
    try:
        model(ids)
        raise RuntimeError('model did not call lm_head')
    except HeadInput as found:
        x = found.args[0].flatten(0, 1)
    finally:
        hook.remove()
    y = labels.flatten()
    total = None
    target_sum = x.new_zeros(y.shape)
    for start in range(0, model.config.vocab_size, size):
        end = min(model.config.vocab_size, start + size)
        classes = [index for index in range(start, end) if index != omitted]
        if not classes:
            continue
        index = torch.tensor(classes, device=x.device)
        logits = 15 * torch.tanh(torch.nn.functional.linear(
            x, model.lm_head.weight[index]).float() / 15)
        matches = y[:, None] == index[None, :]
        inside = matches.any(-1)
        target = torch.where(inside, logits.gather(
            1, matches.to(torch.int64).argmax(-1, keepdim=True)).squeeze(1), 0.)
        part = logits.logsumexp(-1)
        total = part if total is None else torch.logaddexp(total, part)
        target_sum = target_sum + target
    valid = y != -1
    if not valid.any():
        raise AssertionError('comparison batch has no valid labels')
    return (total - target_sum)[valid].mean()


def labels_for(seed, step):
    generator = torch.Generator().manual_seed(seed * 100 + step)
    ids = torch.randint(256, (2, 17), generator=generator)
    ids = torch.where(ids >= 129, ids + 1, ids)
    inputs = ids[:, :-1]
    labels = ids[:, 1:].clone()
    labels[0, :] = -1
    forced = torch.tensor([0, 63, 64, 255, 256, 63, 256])
    labels[1, :len(forced)] = forced
    labels[1, 7:9] = -1
    return inputs, labels


def finite_tree(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(key) and finite_tree(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(item) for item in value)
    if isinstance(value, float):
        return value == value and abs(value) != float('inf')
    return True


def tree_max(left, right, path='optimizer'):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        if left.shape != right.shape:
            raise AssertionError(f'{path}: shape mismatch {left.shape} != {right.shape}')
        return (float((left - right).abs().max()) if left.numel() else 0.), path
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            raise AssertionError(f'{path}: state keys differ')
        pairs = [tree_max(left[key], right[key], f'{path}.{key}') for key in left]
        return max(pairs, default=(0., path), key=lambda pair: pair[0])
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError(f'{path}: state lengths differ')
        pairs = [tree_max(a, b, f'{path}[{index}]')
                 for index, (a, b) in enumerate(zip(left, right, strict=True))]
        return max(pairs, default=(0., path), key=lambda pair: pair[0])
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)), path
    if left != right:
        raise AssertionError(f'{path}: nonnumeric state differs')
    return 0., path


def clock_values(value, path='optimizer'):
    if isinstance(value, dict):
        found = []
        for key, item in value.items():
            if key == 'step':
                found.append((f'{path}.step', item))
            else:
                found.extend(clock_values(item, f'{path}.{key}'))
        return found
    if isinstance(value, (list, tuple)):
        return [pair for index, item in enumerate(value)
                for pair in clock_values(item, f'{path}[{index}]')]
    return []


def parameter_max(left, right):
    pairs = []
    for (name, p), (other_name, q) in zip(left.named_parameters(), right.named_parameters(), strict=True):
        if name != other_name:
            raise AssertionError('parameter order differs')
        pairs.append((float((p - q).abs().max()), name))
    return max(pairs, default=(0., ''), key=lambda pair: pair[0])


def gradient_max(left, right):
    pairs = []
    for (name, p), (other_name, q) in zip(left.named_parameters(), right.named_parameters(), strict=True):
        if name != other_name or p.grad is None or q.grad is None:
            raise AssertionError(f'missing or reordered gradient: {name}')
        pairs.append((float((p.grad - q.grad).abs().max()), name))
    return max(pairs, default=(0., ''), key=lambda pair: pair[0])


def model_for(GPT, GPTConfig, seed):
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


def controls(GPT, GPTConfig):
    model = model_for(GPT, GPTConfig, 4031)
    optimizer = model.setup_optimizer()
    target = model.value_embeds['0'].weight
    group = group_for(optimizer, target)
    if group['kind'] != 'adamw':
        raise AssertionError('injected-gradient target is not in its expected AdamW group')
    x, y = labels_for(4031, 1)
    with torch.no_grad():
        dense = model(x, y)
        repeat = model(x, y)
        omission_gap = float((tile_loss(model, x, y, 64, omitted=129) - dense).abs())
        single_tile = float((tile_loss(model, x, y, 257) - dense).abs())
    if float((dense - repeat).abs()) != 0:
        raise AssertionError('dense-repeat control failed')
    if omission_gap <= .001:
        raise AssertionError(f'omitted-class control failed: {omission_gap}')
    if single_tile > 2e-6:
        raise AssertionError(f'single-tile control failed: {single_tile}')
    before = target.detach().clone()
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    target.grad.fill_(1.)
    optimizer.step()
    injected_change = float((target - before).detach().abs().max())
    if injected_change <= 0:
        raise AssertionError('injected-gradient control did not move target parameter')
    if not finite_tree((model.state_dict(), optimizer.state_dict(), target)):
        raise AssertionError('control produced nonfinite state')
    logits = model(x)
    expected_logits = (2, 16, model.config.vocab_size)
    if tuple(x.shape) != (2, 16) or tuple(y.shape) != (2, 16) or tuple(logits.shape) != expected_logits:
        raise AssertionError(f'fixture tensor shape mismatch: inputs={tuple(x.shape)}, labels={tuple(y.shape)}, logits={tuple(logits.shape)}')
    return dict(dense_repeat=0., omitted_class_129_gap=omission_gap,
                single_tile_loss_gap=single_tile, injected_gradient_change=injected_change,
                group_kind=group['kind'], all_ignored_sequence_with_valid_peer=True,
                inputs_shape=list(x.shape), labels_shape=list(y.shape), logits_shape=list(logits.shape),
                configured_vocab=model.config.vocab_size, output_vocab=logits.shape[-1])


def one(GPT, GPTConfig, seed, width, output, path):
    left = model_for(GPT, GPTConfig, seed)
    right = copy.deepcopy(left)
    opt_left, opt_right = left.setup_optimizer(), right.setup_optimizer()
    rows = []
    gates = dict(loss=2e-6, gradient=2e-5, parameter=2e-4,
                 optimizer_state=2e-4, logits_second_input=2e-3)
    for step in range(1, 17):
        x, y = labels_for(seed, step)
        loss_left = left(x, y)
        loss_right = tile_loss(right, x, y, width)
        loss_gap = abs(float(loss_left.detach() - loss_right.detach()))
        loss_left.backward()
        loss_right.backward()
        gradient, gradient_name = gradient_max(left, right)
        gradients_finite = all(torch.isfinite(parameter.grad).all()
                               for parameter in left.parameters()) and all(
            torch.isfinite(parameter.grad).all() for parameter in right.parameters())
        if not gradients_finite:
            raise ValueError(f'nonfinite gradients seed={seed} tile={width} step={step}')
        opt_left.step()
        opt_right.step()
        opt_left.zero_grad(set_to_none=True)
        opt_right.zero_grad(set_to_none=True)
        optimizer_left, optimizer_right = opt_left.state_dict(), opt_right.state_dict()
        optimizer_gap, optimizer_name = tree_max(optimizer_left, optimizer_right)
        clocks_left, clocks_right = clock_values(optimizer_left), clock_values(optimizer_right)
        if clocks_left != clocks_right:
            raise AssertionError(f'optimizer clocks differ at seed={seed} tile={width} step={step}')
        parameter, parameter_name = parameter_max(left, right)
        x2, _ = labels_for(seed + 9000, step)
        with torch.no_grad():
            logits = float((left(x2) - right(x2)).abs().max())
        values = dict(loss=loss_gap, gradient=gradient, parameter=parameter,
                      optimizer_state=optimizer_gap, logits_second_input=logits)
        if step in (1, 4, 16):
            finite = finite_tree((loss_left, loss_right, left.state_dict(), right.state_dict(),
                                  opt_left.state_dict(), opt_right.state_dict()))
            if not finite:
                raise ValueError(f'nonfinite state seed={seed} tile={width} step={step}')
            ratio = max(values[name] / gates[name] for name in gates)
            row = dict(seed=seed, tile=width, step=step, values=values,
                       first_gradient_tensor=gradient_name, parameter_tensor=parameter_name,
                       optimizer_tensor=optimizer_name, finite=True,
                       normalized_violation_ratio=ratio)
            rows.append(row)
            output['rows'].append(row)
            output['controls'] = output.get('controls')
            path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
            for name in gates:
                if values[name] > gates[name]:
                    output['status'] = 'valid_gate_miss'
                    output['first_miss'] = dict(**row, category=name)
                    path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
                    return False
    return True


def should_stop(passed):
    return not passed


def self_test():
    labels = torch.tensor([[-1, -1, -1], [0, 63, 256]])
    if bool((labels[0] != -1).any()) or not bool((labels[1] != -1).any()):
        raise AssertionError('all-ignored row fixture is invalid')
    params = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    fake = type('Optimizer', (), {'param_groups': [{'params': [params[0]]}, {'params': [params[1]]}]})()
    if group_for(fake, params[1]) is not fake.param_groups[1]:
        raise AssertionError('identity-based optimizer group lookup failed')
    if group_for(fake, params[1]) == fake.param_groups[1] and group_for(fake, params[0]) is fake.param_groups[0]:
        print('PASS: unrelated tiny ignored-row and identity-group fixtures')
    if not should_stop(False) or should_stop(True):
        raise AssertionError('hard-stop condition is invalid')
    print('PASS: first miss stops; passing comparison continues')


def main():
    if sys.argv[1:] == ['--self-test']:
        self_test()
        return
    pilot = len(sys.argv) == 5 and sys.argv[1] == '--pilot'
    if pilot:
        output_path = Path(sys.argv[2]).resolve()
        seeds = [int(sys.argv[3])]
        checkout = sys.argv[4]
    elif len(sys.argv) == 2:
        output_path = Path(__file__).resolve().parents[1] / 'studies/head-tail-module-map/cpu.json'
        seeds = [5111, 5112, 5113]
        checkout = sys.argv[1]
    else:
        raise SystemExit('usage: head_tail_module_map.py PINNED_CHECKOUT | --pilot OUTPUT SEED PINNED_CHECKOUT | --self-test')
    pin(checkout)
    from nanochat.gpt import GPT, GPTConfig
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = dict(torch=torch.__version__, device='cpu', threads=torch.get_num_threads(),
                  status='pilot_started' if pilot else 'started', seeds=seeds, rows=[])
    try:
        output['controls'] = controls(GPT, GPTConfig)
    except Exception as error:
        output['status'] = 'control_failure'
        output['failure'] = f'{type(error).__name__}: {error}'
        output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
        print(json.dumps(output, indent=2, allow_nan=False))
        return 2
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    for seed in output['seeds']:
        for width in (64, 257):
            print(f'Running seed={seed} tile={width}', file=sys.stderr, flush=True)
            try:
                passed = one(GPT, GPTConfig, seed, width, output, output_path)
            except Exception as error:
                output['status'] = 'control_failure' if isinstance(error, AssertionError) else 'nonfinite_or_runtime_failure'
                output['failure'] = f'{type(error).__name__}: {error}'
                output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
                print(json.dumps(output, indent=2, allow_nan=False))
                return 2
            if should_stop(passed):
                print(json.dumps(output, indent=2, allow_nan=False))
                return 0
    output['status'] = 'pilot_completed' if pilot else 'completed'
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

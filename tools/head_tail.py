"""Reserved-seed CPU durability check for tiled full-support head loss."""
import copy
import json
import sys
from pathlib import Path

from pin import pin
pin(sys.argv[1])
import torch
from torch.utils.checkpoint import checkpoint
from nanochat.gpt import GPT, GPTConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

class HeadInput(Exception):
    pass

def take_input(module, args):
    raise HeadInput(args[0])

def tile(x, w, local_target, inside):
    z = 15 * torch.tanh(torch.nn.functional.linear(x, w).float() / 15)
    target = z.gather(-1, local_target[:, None]).squeeze(1)
    return z.logsumexp(-1), torch.where(inside, target, 0.)

def streamed(m, ids, labels, size, omitted=None):
    hook = m.lm_head.register_forward_pre_hook(take_input)
    try:
        m(ids)
        raise RuntimeError('Head missing')
    except HeadInput as found:
        x = found.args[0].flatten(0, 1)
    finally:
        hook.remove()
    y = labels.flatten()
    z = None
    correct = x.new_zeros(y.shape)
    for start in range(0, m.config.vocab_size, size):
        end = min(m.config.vocab_size, start + size)
        classes = [j for j in range(start, end) if j != omitted]
        if not classes:
            continue
        index = torch.tensor(classes, device=x.device)
        logits = 15 * torch.tanh(torch.nn.functional.linear(x, m.lm_head.weight[index]).float() / 15)
        loc = y[:, None] == index[None, :]
        inside = loc.any(-1)
        target = torch.where(inside, logits.gather(1, loc.to(torch.int64).argmax(-1, keepdim=True)).squeeze(1), 0.)
        part = logits.logsumexp(-1)
        z = part if z is None else torch.logaddexp(z, part)
        correct = correct + target
    return (z - correct)[y != -1].mean()

def finite_tree(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(k) and finite_tree(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, float):
        return value == value and abs(value) != float('inf')
    return True

def max_tree(a, b, path='state'):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape:
            raise AssertionError(f'{path}: state shape {a.shape} != {b.shape}')
        return float((a - b).abs().max()) if a.numel() else 0., path
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            raise AssertionError(f'{path}: state keys differ')
        out = (0., path)
        for key in a:
            pair = max_tree(a[key], b[key], f'{path}.{key}')
            if pair[0] > out[0]:
                out = pair
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f'{path}: state lengths differ')
        out = (0., path)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            pair = max_tree(x, y, f'{path}[{i}]')
            if pair[0] > out[0]:
                out = pair
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a != b:
            return abs(float(a) - float(b)), path
        return 0., path
    if a != b:
        raise AssertionError(f'{path}: nonnumeric state differs: {a!r} != {b!r}')
    return 0., path

def tensor_max(a, b):
    out = (0., '')
    for (name, p), (other_name, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        if name != other_name:
            raise AssertionError('parameter order differs')
        pair = (float((p - q).abs().max()), name)
        if pair[0] > out[0]:
            out = pair
    return out

def grads_max(a, b):
    out = (0., '')
    for (name, p), (other_name, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        if name != other_name or p.grad is None or q.grad is None:
            raise AssertionError(f'missing or reordered gradient: {name}')
        pair = (float((p.grad - q.grad).abs().max()), name)
        if pair[0] > out[0]:
            out = pair
    return out

def ids_for(seed, step):
    g = torch.Generator().manual_seed(seed * 100 + step)
    ids = torch.randint(256, (2, 17), generator=g)
    ids = torch.where(ids >= 129, ids + 1, ids)
    x = ids[:, :-1]
    y = ids[:, 1:].clone()
    forced = [0, 63, 64, 255, 256, 63, 256]
    y.reshape(-1)[:len(forced)] = torch.tensor(forced)
    y.reshape(-1)[7] = -1
    y.reshape(-1)[8] = -1
    return x, y

def one(seed, width):
    torch.manual_seed(seed)
    a = GPT(GPTConfig(sequence_len=16, n_layer=3, n_head=2, n_kv_head=1,
                      n_embd=64, vocab_size=257))
    a.init_weights()
    with torch.no_grad():
        for block in a.transformer.h:
            block.attn.c_proj.weight.normal_(0, .04)
            block.mlp.c_proj.weight.normal_(0, .04)
        a.smear_lambda.fill_(.25)
    b = copy.deepcopy(a)
    opt_a, opt_b = a.setup_optimizer(), b.setup_optimizer()
    cx, cy = ids_for(seed + 19000, 1)
    with torch.no_grad():
        dense_control = a(cx, cy)
        dense_repeat = a(cx, cy)
        omission_gap = float((streamed(a, cx, cy, width, omitted=129) - dense_control).abs())
    if float((dense_repeat - dense_control).abs()) != 0:
        raise AssertionError(f'dense-repeat control failed at seed={seed} tile={width}')
    if omission_gap <= .001:
        raise AssertionError(f'omission control failed at seed={seed} tile={width}: {omission_gap}')
    rows = []
    for step in range(1, 17):
        x, y = ids_for(seed, step)
        la = a(x, y)
        lb = streamed(b, x, y, width)
        gap = abs(float(la.detach() - lb.detach()))
        la.backward()
        lb.backward()
        grad, grad_name = grads_max(a, b)
        gradients_finite = all(torch.isfinite(p.grad).all() for p in a.parameters()) and all(
            torch.isfinite(p.grad).all() for p in b.parameters())
        opt_a.step()
        opt_b.step()
        opt_a.zero_grad(set_to_none=True)
        opt_b.zero_grad(set_to_none=True)
        state, state_name = max_tree(opt_a.state_dict(), opt_b.state_dict(), 'optimizer')
        param, param_name = tensor_max(a, b)
        x2, _ = ids_for(seed + 9000, step)
        with torch.no_grad():
            logits = float((a(x2) - b(x2)).abs().max())
        if step in (1, 4, 16):
            rows.append(dict(step=step, loss=gap, gradient=grad, gradient_tensor=grad_name,
                             parameter=param, parameter_tensor=param_name,
                             optimizer_state=state, optimizer_tensor=state_name,
                             logits_second_input=logits,
                             finite=gradients_finite and all(finite_tree(v) for v in (
                                 la, lb, a.state_dict(), b.state_dict(), opt_a.state_dict(), opt_b.state_dict()))))
    return dict(seed=seed, tile=width, checkpoints=rows,
                omission_gap=omission_gap, dense_repeat=float((dense_repeat - dense_control).abs()))

if __name__ == '__main__':
    with torch.no_grad():
        output = dict(torch=torch.__version__, device='cpu', threads=torch.get_num_threads(), rows=[])
    for seed in (3111, 3112, 3113):
        for width in (64, 257):
            print(f'Running seed={seed} tile={width}', file=sys.stderr, flush=True)
            output['rows'].append(one(seed, width))
    print(json.dumps(output, indent=2, allow_nan=False))

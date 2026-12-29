"""Check an exact-support CE implementation. Diagnostic CPU prototype, no speed claim."""
import copy
import json
import sys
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

def streamed(m, ids, labels, size, omit=False):
    hook = m.lm_head.register_forward_pre_hook(take_input)
    try:
        m(ids)
        raise RuntimeError('Head missing')
    except HeadInput as found:
        x = found.args[0].flatten(0, 1)
    finally:
        hook.remove()
    y = labels.flatten()
    # Negative control chooses a class absent from all labels.
    end = m.config.vocab_size - int(omit)
    z = None
    correct = x.new_zeros(y.shape)
    for start in range(0, end, size):
        w = m.lm_head.weight[start:min(end,start+size)]
        loc = y - start
        part, target = checkpoint(tile, x, w, loc.clamp(0,len(w)-1),
                                  (loc >= 0) & (loc < len(w)), use_reentrant=False)
        z = part if z is None else torch.logaddexp(z, part)
        correct = correct + target
    return (z-correct)[y != -1].mean()

def maximum(dense, other, grad=False):
    values = {}
    for (name, p), (key, q) in zip(dense.named_parameters(), other.named_parameters(), strict=True):
        if key != name:
            raise ValueError('Parameter order')
        if grad:
            p,q = p.grad,q.grad
        if p is None or q is None or not torch.isfinite(p-q).all():
            raise ValueError(name)
        values[name] = float((p-q).detach().abs().max())
    return max(values.values()), max(values, key=values.get)

def trial(seed, width):
    torch.manual_seed(seed)
    a = GPT(GPTConfig(sequence_len=16, n_layer=3, n_head=2, n_kv_head=1,
                      n_embd=64, vocab_size=257))
    a.init_weights()
    with torch.no_grad():
        for b in a.transformer.h:
            b.attn.c_proj.weight.normal_(0,.04)
            b.mlp.c_proj.weight.normal_(0,.04)
        a.smear_lambda.fill_(.25)
    b = copy.deepcopy(a)
    optim = [m.setup_optimizer() for m in (a,b)]
    ids = torch.randint(256,(2,17))
    ids[0,0] = 256
    x,y = ids[:,:-1],ids[:,1:].clone()
    y[0,2] = -1
    loss = a(x,y)
    alt = streamed(b,x,y,width)
    with torch.no_grad():
        noop = abs(float(a(x,y) - loss))
        mutant = abs(float(streamed(b,x,y,width,omit=True)-loss))
    loss.backward()
    alt.backward()
    grads = maximum(a,b,True)
    for opt in optim:
        opt.step()
    params = maximum(a,b)
    with torch.no_grad():
        drift = float((a(x)-b(x)).abs().max())
    return dict(seed=seed,tile=width,dense=float(loss.detach()),
                loss_gap=abs(float((loss-alt).detach())),noop=noop,omission=mutant,
                gradient=grads,weight=params,next_logits=drift)

if __name__ == '__main__':
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        data = [trial(s,w) for s in [3101,3102,3103] for w in [64,257]]
    print(json.dumps(dict(torch=torch.__version__, rows=data), indent=2, allow_nan=False))

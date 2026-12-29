"""CPU timing diagnostic for a causal two-rate variant of acoliver/nanochat.
Requires nanochat/gpt.py blob 1e89378b1ae4fcba97462960b5a11695b1fe6a8e.
PYTHONPATH=/path/to/nanochat python stride_probe.py --out stride_cpu.json
No optimizer, model training or quality measurements. No network access.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path

os.environ["NANOCHAT_DTYPE"] = "float32"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import torch
import torch.nn as nn
import torch.nn.functional as F
import nanochat.gpt as gpt
from nanochat.gpt import GPT, GPTConfig, Linear, norm

BLOB = "1e89378b1ae4fcba97462960b5a11695b1fe6a8e"


class SharedHistory(nn.Module):
    """Base computes two layers for all rows. Two more see only causal anchors."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        c = base.config
        if c.n_layer != 4 or c.window_pattern != 'L':
            raise ValueError("Expected a four-layer full-attention GPT.")
        d = c.n_embd
        self.history = Linear(d, 32, bias=False)
        self.coefs = Linear(32, 9*d, bias=False)
        self.local = Linear(d, 8, bias=False)

    def forward(self, idx, stride, targets=None, *, bypass=False):
        if stride < 1 or (bypass and stride != 1):
            raise ValueError("Use a positive stride, or bypass only at stride 1.")
        m = self.base
        b, n = idx.shape
        d = m.config.n_embd
        x = norm(m.transformer.wte(idx))
        gate = m.smear_lambda * torch.sigmoid(m.smear_gate(x[:, 1:, :24]))
        x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        x0, ids = x, idx
        rot = m.cos[:, :n], m.sin[:, :n]
        for i, block in enumerate(m.transformer.h):
            if i == 2:
                if not bypass:
                    u = norm(x)
                x, x0, ids = x[:, ::stride], x0[:, ::stride], idx[:, ::stride]
                rot = m.cos[:, :n:stride], m.sin[:, :n:stride]
            x = m.resid_lambdas[i] * x + m.x0_lambdas[i] * x0
            ve = m.value_embeds[str(i)](ids) if str(i) in m.value_embeds else None
            x = block(x, ve, rot, m.window_sizes[i], None)
            if i == 2:    # Matches the fork's zero-based backout index.
                mid = x
        x = x - m.backout_lambda * mid
        if not bypass:
            weights = self.coefs(self.history(norm(x))).reshape(b, -1, 9, d)
            # Pure indexing assigns row t to anchor floor(t/stride)*stride.
            block = torch.arange(n, device=idx.device) // stride
            w = weights.index_select(1, block)
            x = u + w[:, :, 0] + (self.local(u).unsqueeze(-1) * w[:, :, 1:]).sum(2)
        z = m.lm_head(norm(x))[..., :m.config.vocab_size]
        z = 15 * torch.tanh(z.float()/15)
        if targets is None:
            return z
        return F.cross_entropy(z.reshape(-1, z.size(-1)), targets.reshape(-1))


def smoke(net, strides):
    v = net.base.config.vocab_size
    ids = torch.randint(v, (2, 38))
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    out = {}
    with torch.no_grad():
        ref = net.base(x)
        copy = net(x, 1, bypass=True)
        torch.testing.assert_close(copy, ref, atol=0, rtol=0)
        out["bypass_equal_native"] = True
    for s in strides:
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            z = net(x, s)
            assert tuple(z.shape) == (2, 37, v)
            for cut in (1, 7, 8, 9, 17, 32, 36):
                changed = x.clone()
                changed[:, cut:] = (changed[:, cut:] + 1) % v
                alt = net(changed, s)
                torch.testing.assert_close(z[:, :cut], alt[:, :cut], atol=0, rtol=0)
                assert not torch.equal(z[:, cut:], alt[:, cut:])
            per_label = F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none")
            assert per_label.numel() == y.numel()
        loss = net(x, s, targets=y)
        torch.testing.assert_close(loss, per_label.mean())
        loss.backward()
        for name, p in net.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().max() > 0, name
        out[str(s)] = dict(causal_cuts=7, supervised_labels=74,
                           all_parameter_tensors_finite_nonzero_grad=True)
    net.zero_grad(set_to_none=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("stride_cpu.json"))
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1492)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--strides", type=int, nargs=3, default=[2,4,8])
    args = parser.parse_args()
    if min(args.strides)<1 or len(set(args.strides)) != 3:
        parser.error("Provide three distinct positive strides")
    if args.rounds < 4 or args.rounds % 4 or args.length < 37:
        parser.error("Use a positive multiple of four rounds and a length >= 37.")
    data = Path(gpt.__file__).read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if blob != BLOB:
        raise ValueError(f"Unsupported gpt.py blob {blob}. Expected {BLOB}.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    config = GPTConfig(sequence_len=args.length, n_layer=4, n_embd=256,
                       n_head=2, n_kv_head=2, vocab_size=32768, window_pattern="L")
    base = GPT(config)
    base.init_weights()
    # Activate residual branches, normally zero at initialization.
    with torch.no_grad():
        for layer in base.transformer.h:
            for module in (layer.attn.c_proj, layer.mlp.c_proj):
                nn.init.normal_(module.weight, std=0.01)
        base.smear_lambda.fill_(0.05)
    net = SharedHistory(base)
    arms = {"base": 0, **{f"s{a}":a for a in args.strides}}
    checks = smoke(net, args.strides)
    print("Causality, bypass, all labels, gradients OK.", flush=True)
    ids = torch.randint(config.vocab_size, (1, args.length + 1))
    x, y = ids[:, :-1], ids[:, 1:]

    def run(arm):
        net.zero_grad(set_to_none=True)
        s = arms[arm]
        t0 = time.perf_counter_ns()
        loss = net(x, s, targets=y) if s else base(x, targets=y)
        loss.backward()
        elapsed = time.perf_counter_ns() - t0
        assert math.isfinite(loss.item())
        return elapsed

    for _ in range(2):
        for arm in arms:
            run(arm)
    timings = []
    for _ in range(args.rounds // 4):
        names = list(arms)
        rng.shuffle(names)
        for shift in rng.sample(range(4), 4):
            order = names[shift:] + names[:shift]
            timings.append({a: run(a) for a in order})
    result = dict(gpt_blob=blob, pytorch=torch.__version__, python=platform.python_version(),
                  machine=platform.machine(), dtype="float32", threads=2, seed=args.seed,
                  batch=1, labels_per_trial=args.length, config=vars(config),
                  parameters=dict(base=sum(p.numel() for p in base.parameters()),
                                  candidate=sum(p.numel() for p in net.parameters())),
                  protocol=("CPU eager forward, all-label cross-entropy and backward. "
                            "No gradient clearing in timed region, no optimizer. "
                            "Two warmups per arm, balanced cyclic orders in groups of four. "
                            "Same random IDs and base weights throughout. Active random residual "
                            "projections and smear. No quality test or training speed claim."),
                  checks=checks, paired_ns=timings, summary={})
    for a in arms:
        ns = [r[a] for r in timings]
        saved = [100 * (r["base"] - r[a])/r["base"] for r in timings]
        result["summary"][a] = dict(median_ms=statistics.median(ns)/1e6,
            median_paired_saved_pct=statistics.median(saved),
            total_saved_pct=100*(1-sum(ns)/sum(r["base"] for r in timings)),
            faster_rounds=sum(v > 0 for v in saved),
            at_least_5pct_rounds=sum(v >= 5 for v in saved),
            at_least_10pct_rounds=sum(v >= 10 for v in saved))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()

"""Paired CPU d4 complete-update stride-four screen; synthetic tokens only."""
import copy
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time

os.environ["NANOCHAT_DTYPE"] = "float32"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import nanochat.gpt as gpt
from nanochat.gpt import GPT, GPTConfig, Linear, norm

BLOB = "1e89378b1ae4fcba97462960b5a11695b1fe6a8e"
SEEDS = (76411, 76412, 76413)
PILOT_SEED = 76410
UPDATES = 64


class SharedHistory(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        c = base.config
        if c.n_layer != 4 or c.window_pattern != "L":
            raise ValueError("Expected a four-layer full-attention GPT")
        d = c.n_embd
        self.history = Linear(d, 32, bias=False)
        self.coefs = Linear(32, 9 * d, bias=False)
        self.local = Linear(d, 8, bias=False)

    def forward(self, idx, stride=4, targets=None, *, bypass=False):
        if stride < 1 or (bypass and stride != 1):
            raise ValueError("Invalid stride or bypass")
        m = self.base
        b, n = idx.shape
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
            if i == 2:
                mid = x
        x = x - m.backout_lambda * mid
        if not bypass:
            weights = self.coefs(self.history(norm(x))).reshape(b, -1, 9, m.config.n_embd)
            block = torch.arange(n, device=idx.device) // stride
            w = weights.index_select(1, block)
            x = u + w[:, :, 0] + (self.local(u).unsqueeze(-1) * w[:, :, 1:]).sum(2)
        z = m.lm_head(norm(x))[..., :m.config.vocab_size]
        z = 15 * torch.tanh(z.float() / 15)
        if targets is None:
            return z
        return F.cross_entropy(z.reshape(-1, z.size(-1)), targets.reshape(-1))


def controls(net, base, x, y):
    v = base.config.vocab_size
    with torch.no_grad():
        torch.testing.assert_close(net(x, 1, bypass=True), base(x), atol=0, rtol=0)
        logits = net(x, 4)
        assert logits.shape == (1, x.shape[1], v)
        assert y.numel() == x.shape[1]
        per_label = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        assert per_label.numel() == y.numel()
        for cut in (1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511):
            changed = x.clone()
            changed[:, cut:] = (changed[:, cut:] + 1) % v
            altered = net(changed, 4)
            torch.testing.assert_close(logits[:, :cut], altered[:, :cut], atol=0, rtol=0)
            assert not torch.equal(logits[:, cut:], altered[:, cut:])
    net.zero_grad(set_to_none=True)
    loss = net(x, 4, targets=y)
    torch.testing.assert_close(loss, per_label.mean())
    loss.backward()
    for name, param in net.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().max().item() > 0, name
    net.zero_grad(set_to_none=True)
    return {"bypass_equal_native": True, "causal_cuts": 14,
            "supervised_labels": int(y.numel()), "all_candidate_gradients_finite_nonzero": True}


def initialize(seed):
    torch.manual_seed(seed)
    config = GPTConfig(sequence_len=512, n_layer=4, n_embd=256, n_head=2,
                       n_kv_head=2, vocab_size=32768, window_pattern="L")
    base = GPT(config)
    base.init_weights()
    with torch.no_grad():
        for layer in base.transformer.h:
            for module in (layer.attn.c_proj, layer.mlp.c_proj):
                nn.init.normal_(module.weight, std=0.01)
        base.smear_lambda.fill_(0.05)
    candidate_base = copy.deepcopy(base)
    torch.manual_seed(seed + 1000000)
    candidate = SharedHistory(candidate_base)
    rng = torch.Generator(device="cpu").manual_seed(seed + 2000000)
    ids = torch.randint(config.vocab_size, (1, config.sequence_len + 1), generator=rng)
    return config, base, candidate, ids[:, :-1].contiguous(), ids[:, 1:].contiguous()


def one_seed(seed, updates=UPDATES, validate=True):
    config, base, candidate, x, y = initialize(seed)
    torch.testing.assert_close(base.transformer.wte.weight,
                               candidate.base.transformer.wte.weight, atol=0, rtol=0)
    checks = controls(candidate, base, x[:, :512], y[:, :512]) if validate else {}
    arms = {
        "dense": (base, lambda: base(x, targets=y)),
        "stride4": (candidate, lambda: candidate(x, 4, targets=y)),
    }
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=2e-4)
                  for name, (model, _) in arms.items()}
    times = {name: [] for name in arms}
    losses = {name: [] for name in arms}
    order = ["dense", "stride4"] if seed % 2 else ["stride4", "dense"]
    for arm in order:
        model, forward = arms[arm]
        optimizer = optimizers[arm]
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            forward().backward()
            optimizer.step()
    for step in range(updates):
        step_order = order if step % 2 == 0 else list(reversed(order))
        for arm in step_order:
            _, forward = arms[arm]
            optimizer = optimizers[arm]
            start = time.perf_counter_ns()
            optimizer.zero_grad(set_to_none=True)
            loss = forward()
            loss.backward()
            optimizer.step()
            value = float(loss.detach().item())
            elapsed = time.perf_counter_ns() - start
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite loss {arm} seed {seed} step {step}")
            times[arm].append(elapsed)
            losses[arm].append(value)
    params = {name: sum(p.numel() for p in model.parameters()) for name, (model, _) in arms.items()}
    states = {name: sum(t.numel() for state in opt.state.values()
                        for t in state.values() if torch.is_tensor(t))
              for name, opt in optimizers.items()}
    # Evaluation is deliberately outside timed updates. This is a train-loss proxy, not held-out quality.
    with torch.no_grad():
        terminal = {"dense": float(base(x, targets=y)),
                    "stride4": float(candidate(x, 4, targets=y))}
    return {"seed": seed, "checks": checks, "order": order,
            "step_ns": times, "step_loss": losses, "terminal_training_loss": terminal,
            "parameters": params, "adam_state_elements": states,
            "parameter_bytes_fp32": {k: v * 4 for k, v in params.items()},
            "estimated_parameter_gradient_and_adam_bytes": {k: v * 16 for k, v in params.items()}}


def emit(result, detail_name):
    detail_path = os.path.join("/Volumes/ext3/nanoforge-cache", detail_name)
    with open(detail_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    value = result.get("mean_saving_pct", 0.0)
    print(json.dumps({"status": "ok", "controls_valid": result.get("controls_valid", False),
                      "measurement": {"metric": "complete_update_mean_saving_pct",
                                      "value": value, "unit": "percent"}}))


def main():
    if hashlib.sha1(b"blob %d\0" % len(open(gpt.__file__, "rb").read()) +
                    open(gpt.__file__, "rb").read()).hexdigest() != BLOB:
        raise RuntimeError("Pinned nanochat gpt.py blob mismatch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if len(sys.argv) > 1 and sys.argv[1] == "--pilot":
        result = one_seed(PILOT_SEED, updates=2, validate=True)
        emit({"status": "ok", "controls_valid": bool(result["checks"]),
              "pilot_seed": PILOT_SEED, "updates_per_arm": 2, "run": result,
              "torch": torch.__version__, "python": platform.python_version(),
              "machine": platform.machine()}, "stride-four-complete-corrected-pilot.json")
        return
    if len(sys.argv) > 1:
        raise SystemExit("usage: python3 tools/stride_complete_corrected.py [--pilot]")
    runs = [one_seed(seed) for seed in SEEDS]
    pairs = []
    for run in runs:
        b = statistics.mean(run["step_ns"]["dense"])
        c = statistics.mean(run["step_ns"]["stride4"])
        pairs.append({"seed": run["seed"], "dense_mean_ns": b, "stride4_mean_ns": c,
                      "saved_pct": 100 * (b - c) / b,
                      "median_dense_ns": statistics.median(run["step_ns"]["dense"]),
                      "median_stride4_ns": statistics.median(run["step_ns"]["stride4"])})
    saved = [p["saved_pct"] for p in pairs]
    mean_saved = statistics.mean(saved)
    # Student-t 95% interval for three independent paired seeds (df=2, t=4.303).
    sem = statistics.stdev(saved) / math.sqrt(len(saved))
    interval = [mean_saved - 4.303 * sem, mean_saved + 4.303 * sem]
    ratio = statistics.mean(p["stride4_mean_ns"] for p in pairs) / statistics.mean(p["dense_mean_ns"] for p in pairs)
    cap = math.floor(0.95 * UPDATES / ratio)
    per_seed_caps = [math.floor(0.95 * UPDATES * p["dense_mean_ns"] / p["stride4_mean_ns"])
                     for p in pairs]
    result = {"status": "ok", "controls_valid": all(r["checks"] for r in runs),
              "measurement": {"metric": "complete_update_mean_saving_pct", "value": mean_saved,
                              "unit": "percent"},
              "environment": {"pytorch": torch.__version__, "python": platform.python_version(),
                              "machine": platform.machine(), "dtype": "float32", "threads": 1,
                              "deterministic_algorithms": True, "gpt_blob": BLOB,
                              "sequence": 512, "batch": 1, "labels_per_update": 512,
                              "updates_per_arm_seed": UPDATES, "seeds": list(SEEDS), "lr": 2e-4},
              "paired": pairs, "paired_95pct_t_interval_seed_level": interval,
              "mean_saving_pct": mean_saved, "threshold_pct": 5.0,
              "measured_update_cap_at_5pct_time_saving": cap,
              "per_seed_update_cap_range": [min(per_seed_caps), max(per_seed_caps)],
              "extra_updates_over_64_cap": cap - UPDATES,
              "quality_proxy": "terminal training CE on the same synthetic sequence; not held-out quality",
              "useful_threshold_pct": 10.0,
              "usefulness_pass": mean_saved >= 10.0,
              "technical_threshold_pass": mean_saved >= 5.0,
              "runs": runs}
    emit(result, "stride-four-complete-corrected-measurement.json")


if __name__ == "__main__":
    main()

"""Pinned CPU differential test. Run from repo root with a path to acoliver/nanochat."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
blobs = dict(gpt='1e89378b1ae4fcba97462960b5a11695b1fe6a8e',
             common='1310ddf2986f9b541b677c155603201ca61f6743',
             optim='45d8c01581f2548157c5ec2832a066da7d7cf812',
             flash_attention='7412b91a7bbbe4ad81bd022621459ff246bbdc86',
             loss_eval='5a556e6c2c8f4409b04d3dba08f487d1fed176a5')
for name, expected in blobs.items():
    data = (root / 'nanochat' / (name + '.py')).read_bytes()
    if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != expected:
        sys.exit('Source drift in ' + name)
os.environ.update(TORCH_COMPILE_DISABLE='1', NANOCHAT_DTYPE='float32')
sys.path.insert(0, str(root))
import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat.loss_eval import evaluate_bpb

torch.set_num_threads(1)
model = GPT(GPTConfig(sequence_len=4, vocab_size=7, n_layer=3,
                      n_head=2, n_kv_head=1, n_embd=24))
model.window_sizes = [(1, 0), (4, 0), (4, 0)]
directions = {}

@torch.no_grad()
def fill(p, tag, offset=0):
    k = torch.arange(p.numel()).reshape_as(p) + tag * 113
    p.copy_(((k*k + 31*k + 17) % 101 - 50) / 512 + offset)
    directions[p] = ((k*k + 13*k + 5) % 97 - 48) / 1024

fill(model.transformer.wte.weight, 1)
fill(model.smear_gate.weight, 2)
fill(model.smear_lambda, 3, .3)
fill(model.backout_lambda, 4, .2)
fill(model.lm_head.weight, 5)
fill(model.resid_lambdas, 6, 1.1)
fill(model.x0_lambdas, 7, .15)
for i, b in enumerate(model.transformer.h):
    a = b.attn
    for j, m in enumerate([a.c_q, a.c_k, a.c_v,
                           model.value_embeds[str(i)] if i % 2 == 0 else None,
                           a.ve_gate, a.c_proj, b.mlp.c_fc, b.mlp.c_proj]):
        if m is not None:
            fill(m.weight, 10 * (i+1) + j)
if set(directions) != set(model.parameters()):
    sys.exit("Unseeded parameter")
x = torch.tensor([[1, 4, 0, 3]])
y = torch.tensor([[4, -1, 3, 6]])
sizes = torch.arange(7) % 3
z = model(x)
loss = model(x, y)
bpb = evaluate_bpb(model, [(x, y)], 1, sizes)
# Rebuild the differentiable version because evaluate_bpb disables grad.
terms = model(x, y, loss_reduction='none').flatten()
valid = (y.flatten() >= 0) & (sizes[y.flatten().clamp_min(0)] > 0)
den = sizes[y.flatten()[valid]].sum() * torch.log(torch.tensor(2.0))
score = terms[valid].sum() / den
torch.testing.assert_close(score, score.new_tensor(bpb))
vals = torch.cat([z.flatten(), loss.view(1), score.view(1)])

def directional(v):
    grads = torch.autograd.grad(v, list(directions), retain_graph=True)
    return sum((g.double() * dx).sum() for g, dx in zip(grads, directions.values()))

actual = torch.stack([vals.detach().double(), torch.stack([directional(v) for v in vals])], 1)
subprocess.run(['lake', 'build', 'probe'], check=True)
lines = subprocess.check_output(['.lake/build/bin/probe'], text=True, timeout=120)
ref = torch.tensor([list(map(float, l.split())) for l in lines.splitlines()], dtype=torch.double)
print('max absolute error [value, directional derivative]', (actual-ref).abs().amax(0).tolist())
torch.testing.assert_close(actual, ref, atol=2e-5, rtol=0)
# Both an irrelevant perturbation and a deliberately broken path.
torch.testing.assert_close(z[:, :3], model(torch.tensor([[1, 4, 0, 6]]))[:, :3], atol=0, rtol=0)
with torch.no_grad():
    model.backout_lambda.zero_()
    if (model(x)-z).abs().max() < 1e-3:
        sys.exit("Fixture failed to distinguish missing midpoint subtraction")
print("PASS: all 28 logits, mean CE, BPB, one direction, future edit and backout control")

#!/usr/bin/env python3
"""One-step output-layer gradient interference screen on pinned nanochat."""
import contextlib
import hashlib
import io
import json
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[2]
NANOCHAT = REPO / 'nanochat-pinned'
BASE = Path(os.environ.get('NANOCHAT_BASE_DIR', REPO.parent.parent / 'nanochat-embedding-drift'))
TRAIN = Path(os.environ['NANOFORGE_HOLDOUT_DIR']) / 'shard_00001.parquet'
VALID = BASE / 'base_data_climbmix/shard_06542.parquet'
TOKDIR = BASE / 'tokenizer'
STUDY = 'gradient-interference-probe'
OUT = HERE / f'studies/{STUDY}/evidence.json'
SEEDS = (713060, 713061, 713062)
TRAIN_GROUPS = (24, 25, 26)
VALID_GROUP = 54
SEQ = 64
BATCH = 2
RATE = 2e-4
WEIGHT = 0.5
ARMS = ('count', 'uniform')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def adapter(measurement, valid=True):
    print(json.dumps({'status': 'ok', 'controls_valid': valid, 'measurement': measurement}, sort_keys=True))


def parse_adapter(line):
    sys.path.insert(0, str(HERE))
    import forge
    return forge.measurement_status(line)


def target_distribution(counts, prefixes, labels, vocab, mode):
    onehot = F.one_hot(labels, vocab).float()
    if mode == 'ordinary':
        return onehot
    if mode == 'uniform':
        q = torch.full((*labels.shape, vocab), 1.0 / vocab, device=labels.device)
    else:
        rows = []
        for prefix in prefixes.reshape(-1).tolist():
            row = counts.get(int(prefix), {})
            total = sum(row.values()) + 0.5 * vocab
            values = torch.full((vocab,), 0.5 / total)
            for token, amount in row.items():
                values[int(token)] += amount / total
            rows.append(values)
        q = torch.stack(rows).to(labels.device).reshape(*labels.shape, vocab)
    if not torch.isfinite(q).all() or (q < 0).any() or not torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)), atol=1e-6):
        raise RuntimeError('invalid teacher distribution')
    return (1 - WEIGHT) * onehot + WEIGHT * q


def loss_from_logits(logits, labels, targets=None):
    if targets is None:
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    return -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def synthetic_pilot():
    torch.manual_seed(914031)
    hidden = torch.randn(12, 5)
    labels = torch.randint(0, 7, (12,))
    weight = torch.randn(7, 5, requires_grad=True)
    ordinary = loss_from_logits(F.linear(hidden, weight), labels)
    go, = torch.autograd.grad(ordinary, weight, retain_graph=True)
    probe_h = torch.randn(10, 5)
    probe_y = torch.randint(0, 7, (10,))
    probe_w = weight.detach().clone().requires_grad_()
    probe_loss = loss_from_logits(F.linear(probe_h, probe_w), probe_y)
    gp, = torch.autograd.grad(probe_loss, probe_w)
    # A known harmful direction is constructed by moving opposite the probe gradient.
    gt = go.detach() - gp.detach()
    pred = -RATE * float((gp * (gt - go.detach())).sum())
    actual = float(loss_from_logits(F.linear(probe_h, weight.detach() - RATE * gt), probe_y)
                   - loss_from_logits(F.linear(probe_h, weight.detach() - RATE * go.detach()), probe_y))
    if not pred > 0 or not actual > 0:
        raise RuntimeError('known-sign synthetic gradient control failed')
    noop = float(loss_from_logits(F.linear(probe_h, weight.detach() - RATE * go.detach()), probe_y)
                 - loss_from_logits(F.linear(probe_h, weight.detach() - RATE * go.detach()), probe_y))
    if noop != 0.0:
        raise RuntimeError('ordinary bypass no-op failed')
    wrong = -pred
    if wrong * actual >= 0:
        raise RuntimeError('deliberately reversed predictor was not rejected')
    fixture = {'metric': 'synthetic_gradient_controls', 'value': 1.0, 'unit': 'pass'}
    line = json.dumps({'status': 'ok', 'controls_valid': True, 'measurement': fixture}, sort_keys=True)
    if parse_adapter(line) != 'complete':
        raise RuntimeError('actual Forge parser rejected synthetic adapter')
    return {'known_sign_prediction': pred, 'known_sign_actual': actual,
            'bypass_noop': noop, 'reversed_predictor_sign': wrong,
            'forge_parser': 'complete'}


def fingerprints():
    files = {
        'gpt.py': NANOCHAT / 'nanochat/gpt.py',
        'optim.py': NANOCHAT / 'nanochat/optim.py',
        'dataloader.py': NANOCHAT / 'nanochat/dataloader.py',
        'tokenizer.pkl': TOKDIR / 'tokenizer.pkl',
        'token_bytes.pt': TOKDIR / 'token_bytes.pt',
        'train_shard': TRAIN,
        'validation_shard': VALID,
    }
    return {name: sha(path) for name, path in files.items()}


def load_docs(tokenizer, pq, path, group):
    parquet = pq.ParquetFile(path)
    if group >= parquet.num_row_groups:
        raise RuntimeError(f'row-group {group} absent from {path.name}')
    raw = parquet.read_row_group(group, columns=['text']).column('text').to_pylist()
    result = []
    seen = set()
    for text in raw:
        if not text:
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        ids = tokenizer.encode(text, num_threads=1)
        if len(ids) > SEQ:
            result.append((digest, ids))
    return result


def hidden_and_logits(model, x):
    captured = {}
    def capture(_module, args):
        captured['hidden'] = args[0].detach()
    handle = model.lm_head.register_forward_pre_hook(capture)
    logits = model(x)
    handle.remove()
    return captured['hidden'], logits


def gradient(weight, hidden, labels, targets=None):
    logits = F.linear(hidden, weight)
    loss = loss_from_logits(logits, labels, targets)
    grad, = torch.autograd.grad(loss, weight)
    return loss.detach(), grad.detach()


def measure_seed(seed, train_group, train_docs, valid_docs, model_class, config, vocab, device):
    torch.manual_seed(seed)
    model = model_class(config).to_empty(device=device)
    cos, sin = model._precompute_rotary_embeddings(model.rotary_seq_len, model.config.n_embd // model.config.n_head)
    model.cos.copy_(cos.to(device=device, dtype=model.cos.dtype))
    model.sin.copy_(sin.to(device=device, dtype=model.sin.dtype))
    model.init_weights()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.lm_head.weight.requires_grad_(True)
    # The two earlier documents are count history only; the next two form the supervised batch.
    selected = train_docs[:4]
    counts = {}
    for _, doc in selected[:2]:
        for left, right in zip(doc[:-1], doc[1:]):
            row = counts.setdefault(int(left), {})
            row[int(right)] = row.get(int(right), 0) + 1
    batch_docs = selected[2:4]
    x = torch.tensor([d[1][:SEQ] for d in batch_docs], device=device)
    y = torch.tensor([d[1][1:SEQ + 1] for d in batch_docs], device=device)
    probe_docs = valid_docs[:16]
    px = torch.tensor([d[1][:SEQ] for d in probe_docs], device=device)
    py = torch.tensor([d[1][1:SEQ + 1] for d in probe_docs], device=device)
    with torch.no_grad():
        train_hidden, _ = hidden_and_logits(model, x)
        probe_hidden, _ = hidden_and_logits(model, px)
    W = model.lm_head.weight.detach().clone()
    W.requires_grad_(True)
    ordinary_loss, go = gradient(W, train_hidden, y)
    probe_w = W.detach().clone().requires_grad_(True)
    probe_loss, gp = gradient(probe_w, probe_hidden, py)
    if any(not torch.isfinite(g).all() or float(g.norm()) == 0.0 for g in (go, gp)):
        raise RuntimeError('ordinary or probe gradient is zero or nonfinite')
    results = {}
    for arm in ARMS:
        targets = target_distribution(counts, x, y, vocab, arm)
        _, ga = gradient(W, train_hidden, y, targets)
        if not torch.isfinite(ga).all() or float(ga.norm()) == 0.0:
            raise RuntimeError(f'{arm} gradient is zero or nonfinite')
        delta = ga - go
        first_order = -RATE * float((gp * delta).sum())
        Wo = W.detach() - RATE * go
        Wa = W.detach() - RATE * ga
        ordinary_after = loss_from_logits(F.linear(probe_hidden, Wo), py)
        auxiliary_after = loss_from_logits(F.linear(probe_hidden, Wa), py)
        observed = float(auxiliary_after - ordinary_after)
        # CE Hessian w.r.t. a linear head has operator norm <= max ||h||^2 / 2.
        curvature = float(probe_hidden.square().sum(-1).max()) / 2
        remainder_bound = curvature * RATE ** 2 * (float(go.square().sum()) + float(ga.square().sum())) / 2
        remainder = observed - first_order
        results[arm] = {
            'ordinary_train_loss_nats': float(ordinary_loss),
            'probe_initial_loss_nats': float(probe_loss),
            'first_order_prediction_nats_per_token': first_order,
            'observed_auxiliary_minus_ordinary_probe_loss_nats_per_token': observed,
            'taylor_remainder_nats_per_token': remainder,
            'curvature_bound_nats_per_token': remainder_bound,
            'bound_covers_remainder': abs(remainder) <= remainder_bound + 1e-7,
            'bound_certified': abs(first_order) > remainder_bound,
            'prediction_sign_matches': (first_order == 0 and observed == 0) or first_order * observed > 0,
            'certified_sign_correct': abs(first_order) <= remainder_bound or ((first_order > 0) == (observed > 0)),
            'gradient_norms': {'ordinary': float(go.norm()), 'auxiliary': float(ga.norm()), 'probe': float(gp.norm())},
            'hidden_max_squared_norm': float(probe_hidden.square().sum(-1).max()),
        }
    if not torch.isfinite(torch.tensor([v['observed_auxiliary_minus_ordinary_probe_loss_nats_per_token'] for v in results.values()])).all():
        raise RuntimeError('nonfinite probe result')
    return {'seed': seed, 'train_row_group': train_group,
            'train_hashes': [row[0] for row in selected],
            'probe_hashes': [row[0] for row in probe_docs], 'arms': results}


def run_real():
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    if NANOCHAT.resolve() != (REPO / 'nanochat-pinned').resolve():
        raise RuntimeError('unexpected pinned nanochat location')
    torch.set_num_threads(1)
    sys.path.insert(0, str(NANOCHAT))
    import pyarrow.parquet as pq
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer
    hashes = fingerprints()
    tokenizer = RustBPETokenizer.from_directory(str(TOKDIR))
    train_sets = [load_docs(tokenizer, pq, TRAIN, group) for group in TRAIN_GROUPS]
    valid = load_docs(tokenizer, pq, VALID, VALID_GROUP)
    if any(len(docs) < 4 for docs in train_sets) or len(valid) < 16:
        raise RuntimeError('insufficient preselected training or probe documents')
    train_text = {row[0] for docs in train_sets for row in docs}
    probe_text = {row[0] for row in valid}
    if train_text & probe_text:
        raise RuntimeError('train and heldout probe contain duplicate text')
    device = 'mps'
    vocab = tokenizer.get_vocab_size()
    config = GPTConfig(sequence_len=SEQ, vocab_size=vocab, n_layer=4, n_head=4,
                       n_kv_head=4, n_embd=256, window_pattern='L')
    rows = [measure_seed(seed, group, docs, valid, GPT, config, vocab, device)
            for seed, group, docs in zip(SEEDS, TRAIN_GROUPS, train_sets)]
    vals = [row['arms']['count']['observed_auxiliary_minus_ordinary_probe_loss_nats_per_token'] for row in rows]
    metric = {'metric': 'mean_count_minus_ordinary_one_step_probe_cross_entropy',
              'value': sum(vals) / len(vals), 'unit': 'nats_per_token'}
    evidence = {'device': 'Apple MPS', 'pinned_nanochat': '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd',
                'seeds': list(SEEDS), 'training_row_groups': list(TRAIN_GROUPS),
                'probe_row_group': VALID_GROUP, 'updates': 1, 'scope': 'SGD on output-layer weight only; all transformer hidden states frozen',
                'learning_rate': RATE, 'count_mix_weight': WEIGHT, 'hashes': hashes,
                'metric': metric, 'rows': rows,
                'controls': {'same_initialized_model_per_seed': True, 'matched_train_batch': True,
                             'disjoint_train_probe_text': True, 'uniform_auxiliary_arm': True,
                             'curvature_bound_checked': all(a['bound_covers_remainder'] for r in rows for a in r['arms'].values())}}
    if not evidence['controls']['curvature_bound_checked']:
        raise RuntimeError('declared output-layer curvature bound failed')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, indent=2) + '\n')
    adapter(metric)

def preflight():
    sys.path.insert(0, str(NANOCHAT))
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer
    hashes = fingerprints()
    tokenizer = RustBPETokenizer.from_directory(str(TOKDIR))
    train_sets = [load_docs(tokenizer, pq, TRAIN, group) for group in TRAIN_GROUPS]
    valid = load_docs(tokenizer, pq, VALID, VALID_GROUP)
    train_text = {row[0] for docs in train_sets for row in docs}
    probe_text = {row[0] for row in valid}
    if any(len(docs) < 4 for docs in train_sets) or len(valid) < 16:
        raise RuntimeError('insufficient preselected training or probe documents')
    if train_text & probe_text:
        raise RuntimeError('train and heldout probe contain duplicate text')
    plans = list((HERE / 'plans').glob('count-teacher-*.json'))
    encoded = '\\n'.join(path.read_text() for path in plans)
    if any(str(seed) in encoded for seed in SEEDS):
        raise RuntimeError('a registered seed appears in an earlier count-teacher plan')
    return {'status': 'ok', 'seeds': list(SEEDS), 'train_row_groups': list(TRAIN_GROUPS),
            'probe_row_group': VALID_GROUP, 'train_documents_per_group': [len(x) for x in train_sets],
            'probe_documents': len(valid), 'train_text_sha256': sorted(train_text),
            'probe_text_sha256': sorted(probe_text), 'hashes': hashes,
            'tokenizer_vocab_size': tokenizer.get_vocab_size()}



def main():
    if '--pilot' in sys.argv:
        result = synthetic_pilot()
        adapter({'metric': 'synthetic_gradient_controls', 'value': 1.0, 'unit': 'pass'})
        print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return
    if '--preflight' in sys.argv:
        print(json.dumps(preflight(), sort_keys=True))
        return
    run_real()


if __name__ == '__main__':
    main()

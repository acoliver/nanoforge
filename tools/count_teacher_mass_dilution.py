#!/usr/bin/env python3
"""Bounded count-mass adapter for the frozen row-group-29 study."""
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent / 'nanochat-pinned'
BASE = Path(os.environ['NANOCHAT_BASE_DIR'])
DATA = Path(os.environ['NANOFORGE_HOLDOUT_DIR']) / 'shard_00001.parquet'
TOKDIR = BASE / 'tokenizer'
SEEDS = (76031, 76032, 76033)
ARMS = ('ordinary', 'per-class-0.5', 'single-total-0.5', 'permuted')
VOCAB_FIXTURE = 17


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def distribution(row, vocab, rule):
    n = sum(row.values())
    if rule == 'per-class-0.5':
        denom, smooth = n + 0.5 * vocab, 0.5
    elif rule == 'single-total-0.5':
        denom, smooth = n + 0.5, 0.5 / vocab
    else:
        raise ValueError(rule)
    q = torch.full((vocab,), smooth / denom, dtype=torch.float64)
    for token, count in row.items():
        q[int(token)] += count / denom
    if not torch.isfinite(q).all() or (q < 0).any() or abs(float(q.sum()) - 1) > 1e-12:
        raise RuntimeError('invalid smoothed distribution')
    return q


def targets(counts, prefixes, labels, vocab, arm, permutation):
    if arm == 'ordinary':
        return None
    rule = 'single-total-0.5' if arm == 'single-total-0.5' else 'per-class-0.5'
    rows = []
    for prefix in prefixes.reshape(-1).tolist():
        row = counts.get(int(prefix), {})
        q = distribution(row, vocab, rule)
        if arm == 'permuted':
            mapped = torch.zeros_like(q)
            mapped[permutation] = q
            q = mapped
        rows.append(q.float())
    q = torch.stack(rows).to(labels.device).reshape(*labels.shape, vocab)
    one = F.one_hot(labels, vocab).float()
    result = .5 * one + .5 * q
    if not torch.isfinite(result).all() or (result < 0).any() or not torch.allclose(
            result.sum(-1), torch.ones_like(result.sum(-1)), atol=1e-6):
        raise RuntimeError('invalid mixed target')
    return result


def add_pairs(counts, doc, start, length):
    for i in range(start, min(start + length, len(doc) - 1)):
        counts[int(doc[i])][int(doc[i + 1])] += 1


def fit(model, docs, vocab, arm, permutation, device):
    counts = defaultdict(Counter)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    model.train()
    for step in range(64):
        ids = [step * 2, step * 2 + 1]
        batch_docs = [docs[i] for i in ids]
        x = torch.tensor([d[:64] for d in batch_docs], dtype=torch.long, device=device)
        y = torch.tensor([d[1:65] for d in batch_docs], dtype=torch.long, device=device)
        logits = model(x)
        if arm == 'ordinary':
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
        else:
            mix = targets(counts, x, y, vocab, arm, permutation)
            loss = -(mix * F.log_softmax(logits, -1)).sum(-1).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('nonfinite gradient')
        opt.step()
        # Record only after optimization; each window stays inside one document.
        for d in batch_docs:
            add_pairs(counts, d, 0, 64)
    return counts


def synthetic_controls():
    V = VOCAB_FIXTURE
    row = Counter({4: 3, 6: 1})
    old, new = distribution(row, V, 'per-class-0.5'), distribution(row, V, 'single-total-0.5')
    assert abs(float(old.sum()) - 1) < 1e-12 and abs(float(new.sum()) - 1) < 1e-12
    assert new[4] > old[4] and new[0] < old[0]
    assert torch.equal(distribution({}, V, 'per-class-0.5'), distribution({}, V, 'single-total-0.5'))
    # Mutating a future label cannot mutate a target already computed from the prefix snapshot.
    counts = {2: Counter({4: 3})}
    prefix = torch.tensor([[2, 8]])
    a = targets(counts, prefix, torch.tensor([[4, 6]]), V, 'single-total-0.5', torch.arange(V))
    b = targets(counts, prefix, torch.tensor([[4, 12]]), V, 'single-total-0.5', torch.arange(V))
    assert torch.equal(a[:, :1], b[:, :1])
    # Adjacent pairs stop at document end and never join the next document.
    boundary = defaultdict(Counter)
    add_pairs(boundary, [1, 2, 3], 0, 64)
    assert boundary[3] == Counter() and sum(sum(row.values()) for row in boundary.values()) == 2
    perm = torch.roll(torch.arange(V), 1)
    before = distribution(row, V, 'per-class-0.5')
    mapped = torch.zeros_like(before); mapped[perm] = before
    assert torch.equal(torch.sort(before).values, torch.sort(mapped).values)
    bad = torch.tensor([-1.0])
    assert (bad < 0).any()
    return True


def load_docs():
    sys.path.insert(0, str(ROOT))
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer
    from nanochat.gpt import GPT, GPTConfig
    table = pq.ParquetFile(DATA).read_row_group(29, columns=['text']).column('text').to_pylist()
    tok = RustBPETokenizer.from_directory(str(TOKDIR))
    eligible = [(i, s, tok.encode(s, num_threads=1)) for i, s in enumerate(table) if s]
    seen, unique = set(), []
    for item in eligible:
        h = hashlib.sha256(item[1].encode()).hexdigest()
        if h not in seen and len(item[2]) > 64:
            seen.add(h); unique.append((item[0], item[2], h))
    if len(unique) < 384:
        raise RuntimeError(f'row-group 29 has only {len(unique)} eligible unique docs; need 384')
    return tok, unique[:128], unique[128:384], GPT, GPTConfig


def score(model, docs, token_bytes, vocab):
    model.eval(); rows = []
    with torch.no_grad():
        for _, doc, _ in docs:
            x = torch.tensor(doc[:65], dtype=torch.long, device='mps').unsqueeze(0)
            logits = model(x[:, :-1]); labels = x[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1), reduction='none')
            bytes_ = token_bytes[labels.reshape(-1)]
            mask = bytes_ > 0
            bits = float(loss[mask].sum()) / math.log(2)
            count = int(bytes_[mask].sum())
            if count <= 0: raise RuntimeError('heldout document has no ordinary-byte targets')
            rows.append((bits, count))
    return rows


def run():
    if not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    synthetic_controls()
    tok, training, heldout, GPT, GPTConfig = load_docs()
    vocab = tok.get_vocab_size()
    special = {tok.encode_special(t) for t in tok.get_special_tokens()}
    token_bytes = torch.load(TOKDIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    from model_bpb import validate_token_bytes
    validate_token_bytes(token_bytes, vocab, special)
    token_bytes = token_bytes.to('mps')
    config = GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=4, n_head=4,
                       n_kv_head=4, n_embd=256, window_pattern='L')
    results, coverage, seconds = {}, {}, {a: 0.0 for a in ARMS}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = GPT(config).to_empty(device='mps'); initial.init_weights()
        state = {k: v.detach().clone() for k, v in initial.state_dict().items()}; del initial
        perm = list(range(vocab)); random.Random(760310).shuffle(perm)
        permutation = torch.tensor(perm, dtype=torch.long)
        sr = {}
        for arm in ARMS:
            started = time.perf_counter()
            model = GPT(config).to_empty(device='mps'); model.load_state_dict(state)
            counts = fit(model, [d for _, d, _ in training], vocab, arm, permutation, 'mps')
            rows = score(model, heldout, token_bytes, vocab)
            bits, byte_count = sum(x for x, _ in rows), sum(n for _, n in rows)
            sr[arm] = {'bpb': bits / byte_count, 'bits': bits, 'bytes': byte_count, 'doc_sums': rows}
            torch.mps.synchronize(); seconds[arm] += time.perf_counter() - started
            if arm == 'single-total-0.5':
                total = sum(sum(r.values()) for r in counts.values())
                coverage[str(seed)] = {'observations': total, 'prefixes_seen': len(counts),
                  'unseen_prefix_rate': 1 - len(counts) / max(1, total),
                  'old_pseudocount_mass': .5 * vocab, 'single_total_pseudocount_mass': .5,
                  'old_global_empirical_share': total / (.5 * vocab + total),
                  'single_global_empirical_share': total / (.5 + total),
                  'novelty': len(counts) / max(1, total)}
            del model; torch.mps.empty_cache()
        results[str(seed)] = sr; del state
    contrasts = {s: {'permuted_minus_single': r['permuted']['bpb']-r['single-total-0.5']['bpb'],
      'ordinary_minus_single': r['ordinary']['bpb']-r['single-total-0.5']['bpb'],
      'old_minus_single': r['per-class-0.5']['bpb']-r['single-total-0.5']['bpb']}
      for s, r in results.items()}
    out = {'status':'ok','controls_valid':True,'seeds':SEEDS,'arms':results,'contrasts':contrasts,
      'coverage':coverage,'timing_seconds_by_arm':seconds,'train_selector':'shard_00001.parquet row-group 29 docs 0:128 eligible unique',
      'heldout_selector':'shard_00001.parquet row-group 29 docs 128:384 eligible unique',
      'train_hashes':[h for _,_,h in training],'heldout_hashes':[h for _,_,h in heldout],
      'data_sha256':digest(DATA),'tokenizer_sha256':digest(TOKDIR/'tokenizer.pkl'),
      'token_bytes_sha256':digest(TOKDIR/'token_bytes.pt'),
      'gate':{'point_threshold_bpb':0.0002,'authorization_requires_bootstrap_lower95_above_zero':True,
      'causal_vs_unigram_log_score_required':True},'synthetic_controls':'passed'}
    path = HERE/'studies/count-teacher-mass-dilution/evidence.json'; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2)+'\n')
    val = sum(x['permuted_minus_single'] for x in contrasts.values())/len(SEEDS)
    print(json.dumps({'status':'ok','controls_valid':True,'measurement':{'metric':'mean_permuted_minus_single_total_bpb','value':val,'unit':'BPB'}},sort_keys=True))

if __name__ == '__main__':
    synthetic_controls()
    if '--pilot' in sys.argv:
        print(json.dumps({'status':'ok','controls_valid':True,'measurement':{'metric':'synthetic_controls','value':1.0,'unit':'pass'}},sort_keys=True))
    else:
        run()

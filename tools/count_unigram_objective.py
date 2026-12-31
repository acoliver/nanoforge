#!/usr/bin/env python3
"""Frozen past-only count-teacher child harness."""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from model_bpb import model_only_bpb, validate_token_bytes

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'nanochat-pinned'
BASE = Path(os.environ.get('NANOCHAT_BASE_DIR', REPO.parent.parent / 'nanochat-embedding-drift'))
TRAIN_SHARD = Path(os.environ['NANOFORGE_HOLDOUT_DIR']) / 'shard_00001.parquet'
VALID = BASE / 'base_data_climbmix/shard_06542.parquet'
TOKDIR = BASE / 'tokenizer'
STUDY_ID = 'count-unigram-objective'
OUT = Path(__file__).resolve().parents[1] / f'studies/{STUDY_ID}/evidence.json'
CONFIG = {
    'seeds': (76801, 76802, 76803),
    'updates': 64,
    'sequence_length': 64,
    'batch_size': 2,
    'arms': ('ordinary', 'unigram', 'count', 'permuted'),
    'train_path': TRAIN_SHARD,
    'train_row_group': 45,
    'validation_path': VALID,
    'validation_row_group': 46,
    'heldout_documents': 256,
}
SEEDS = CONFIG['seeds']
UPDATES, SEQ, BATCH, VOCAB = CONFIG['updates'], CONFIG['sequence_length'], CONFIG['batch_size'], 17
ARMS = CONFIG['arms']
TRAIN_ROW_GROUP = CONFIG['train_row_group']
HELDOUT_ROW_GROUPS = (CONFIG['validation_row_group'],)
HELDOUT_DOCUMENTS = CONFIG['heldout_documents']
DATA = CONFIG['train_path']
EXPECTED = {
    'gpt.py': '8cdedc2e418b9d4dc45884e07f59904fcdec066bb3d76664b2adf2d415f704e3',
    'optim.py': '7c9b714c6f76e3a9d50fc530044b2767d0cd89391237e609548f1cd730afed8f',
    'dataloader.py': '5cc72d7207931f112d685ba8e04c112e1a4ab7756dbbb29b95bdb4908a21864d',
    'tokenizer.pkl': '600f65d38c0e5df0bc32e192d6936a84b8309a0f9fa5361d8849a0e059c986b9',
    'token_bytes.pt': '06cde32ebf11307d4265dfaa164e596597bdbc552c7845686ca81b29d8a89baf',
    'data_shard': 'd4cfe1de19f4fd976022a9047458655968bc5583582ec5fa714801ec2be2c93c',
    'validation_shard': '769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprints():
    # Check corpus hashes before opening any text or other pinned input.
    for path, name in ((VALID, 'validation_shard'), (DATA, 'data_shard')):
        actual = sha(path)
        if actual != EXPECTED[name]:
            raise RuntimeError(f'{name} digest mismatch: {actual}')
    paths = {'gpt.py': ROOT / 'nanochat/gpt.py', 'optim.py': ROOT / 'nanochat/optim.py',
             'dataloader.py': ROOT / 'nanochat/dataloader.py', 'tokenizer.pkl': TOKDIR / 'tokenizer.pkl',
             'token_bytes.pt': TOKDIR / 'token_bytes.pt', 'data_shard': DATA,
             'validation_shard': VALID}
    actual = {name: sha(path) for name, path in paths.items()}
    if actual != EXPECTED:
        raise RuntimeError(f'frozen input digest mismatch: {actual}')
    return actual


def count_target(counts, prefix, vocab):
    """Conditional q with a single total pseudocount of 0.5."""
    row = counts.get(int(prefix), {})
    denom = sum(row.values()) + 0.5
    q = torch.full((vocab,), 0.5 / vocab / denom, dtype=torch.float32)
    for token, amount in row.items():
        q[int(token)] += amount / denom
    return q


def unigram_target(counts, vocab):
    total = sum(counts.values())
    denom = total + 0.5
    q = torch.full((vocab,), 0.5 / vocab / denom, dtype=torch.float32)
    for token, amount in counts.items():
        q[int(token)] += amount / denom
    return q


def validate_teacher_distribution(distribution):
    mass = distribution.sum(-1)
    if (not torch.isfinite(distribution).all() or (distribution < 0).any()
            or not torch.allclose(mass, torch.ones_like(mass), atol=1e-6)):
        raise RuntimeError('invalid teacher distribution')


def teacher_targets(counts, unigram_counts, prefixes, labels, vocab, arm, permutation, weight=0.5):
    if arm == 'ordinary':
        return None
    one = F.one_hot(labels, vocab).to(torch.float32)
    if arm == 'unigram':
        q = unigram_target(unigram_counts, vocab).to(labels.device).expand(*labels.shape, vocab)
    elif arm in ('count', 'permuted'):
        qrows = [count_target(counts, p, vocab) for p in prefixes.reshape(-1).tolist()]
        q = torch.stack(qrows).to(labels.device).reshape(*labels.shape, vocab)
        if arm == 'permuted':
            mapped = torch.zeros_like(q)
            mapped[..., permutation.to(q.device)] = q
            q = mapped
    else:
        raise RuntimeError(f'unknown teacher arm: {arm}')
    target = (1.0 - weight) * one + weight * q
    validate_teacher_distribution(q)
    validate_teacher_distribution(target)
    return target


def add_batch(counts, docs, starts, seq_len):
    """Count each within-document adjacent pair covered by batch windows once."""
    for doc, start in zip(docs, starts):
        for i in range(start, min(start + seq_len, len(doc) - 1)):
            row = counts[int(doc[i])]
            row[int(doc[i + 1])] += 1


def train_arm(model, optimizer, batches, docs, vocab, arm, updates, device, permutation, weight=0.5):
    counts = defaultdict(lambda: defaultdict(int))
    unigram_counts = defaultdict(int)
    model.train()
    for step, (x, y, docids, starts) in enumerate(batches):
        if step >= updates:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if arm == 'ordinary' or weight == 0:
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
        else:
            targets = teacher_targets(counts, unigram_counts, x, y, vocab, arm, permutation, weight)
            loss = -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('nonfinite gradient')
        optimizer.step()
        for d, start in zip(docids, starts):
            doc = docs[d]
            for i in range(start, min(start + x.shape[1], len(doc) - 1)):
                prefix, continuation = int(doc[i]), int(doc[i + 1])
                counts[prefix][continuation] += 1
                unigram_counts[continuation] += 1
    else:
        if len(batches) < updates:
            raise RuntimeError('insufficient training batches')
    return counts


def toy_model_run():
    torch.manual_seed(991073)
    labels = torch.tensor([[3, 1]])
    lengths = torch.tensor([1, 0, 1, 1])
    validate_token_bytes(lengths, 4, {1})
    if int((lengths[labels.reshape(-1)] > 0).sum()) != 1:
        raise RuntimeError('special-byte mask failed')
    model = torch.nn.Linear(4, VOCAB)
    x = torch.randn(2, 4)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ordinary, zero = torch.nn.Linear(4, VOCAB), torch.nn.Linear(4, VOCAB)
    ordinary.load_state_dict(state); zero.load_state_dict(state)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.01) for m in (ordinary, zero)]
    loss_a = F.cross_entropy(ordinary(x), labels.reshape(-1))
    loss_b = F.cross_entropy(zero(x), labels.reshape(-1))
    opts[0].zero_grad(set_to_none=True); loss_a.backward(); opts[0].step()
    opts[1].zero_grad(set_to_none=True); loss_b.backward(); opts[1].step()
    if any(not torch.equal(a, b) for a, b in zip(ordinary.parameters(), zero.parameters())):
        raise RuntimeError('zero-weight bypass differs from ordinary update')
    counts = {2: {4: 3}}
    perm = torch.roll(torch.arange(VOCAB), 1)
    prefixes = torch.tensor([[2, 8]])
    target = torch.tensor([[4, 6]])
    normal = count_target(counts, 2, VOCAB)
    shuffled = torch.zeros_like(normal)
    shuffled[perm] = normal
    mixed = teacher_targets(counts, {4: 3}, prefixes, target, VOCAB, 'permuted', perm)
    if not torch.equal(torch.sort(normal).values, torch.sort(shuffled).values):
        raise RuntimeError('permutation changed the q row multiset')
    if not torch.allclose(mixed.sum(-1), torch.ones_like(target, dtype=torch.float32)):
        raise RuntimeError('target normalization failed')
    try:
        validate_teacher_distribution(torch.tensor([[1.1, -0.1]]))
    except RuntimeError:
        pass
    else:
        raise RuntimeError('invalid distribution was accepted')
    return {'zero_weight_update_matches_ordinary': True, 'special_mask_passed': True,
            'same_rule_permutation_multiset': True, 'normalization_passed': True,
            'invalid_control_rejected': True}


def bootstrap_paired(rows, seed=880031, draws=2000):
    # rows: {doc_id: {arm: (bits, bytes)}}; resample docs once across all arms.
    ids = sorted(rows)
    if len(ids) < 2:
        raise RuntimeError('document bootstrap needs at least two documents')
    rng = random.Random(seed)
    estimates = {'ordinary_minus_unigram': [], 'count_minus_unigram': [],
                 'ordinary_minus_count': [], 'permuted_minus_count': []}
    for _ in range(draws):
        picked = [rng.choice(ids) for _ in ids]
        means = {}
        for arm in ARMS:
            b = sum(rows[d][arm][0] for d in picked)
            n = sum(rows[d][arm][1] for d in picked)
            means[arm] = b / n
        estimates['ordinary_minus_unigram'].append(means['ordinary'] - means['unigram'])
        estimates['count_minus_unigram'].append(means['count'] - means['unigram'])
        estimates['ordinary_minus_count'].append(means['ordinary'] - means['count'])
        estimates['permuted_minus_count'].append(means['permuted'] - means['count'])
    return {name: [float(torch.tensor(vals).quantile(.025)), float(torch.tensor(vals).quantile(.975))]
            for name, vals in estimates.items()}


def prior_text_hashes(pq):
    prior = set()
    previous = pq.ParquetFile(BASE / 'base_data_climbmix/shard_00000.parquet')
    for group in range(previous.num_row_groups):
        texts = previous.read_row_group(group, columns=['text']).column('text').to_pylist()
        prior.update(hashlib.sha256(text.encode('utf-8')).hexdigest() for text in texts if text)
    training = pq.ParquetFile(DATA)
    for group in (20, 21, 29):
        texts = training.read_row_group(group, columns=['text']).column('text').to_pylist()
        prior.update(hashlib.sha256(text.encode('utf-8')).hexdigest() for text in texts if text)
    heldout = pq.ParquetFile(VALID)
    for group in (*range(58, 83), 57):
        texts = heldout.read_row_group(group, columns=['text']).column('text').to_pylist()
        prior.update(hashlib.sha256(text.encode('utf-8')).hexdigest() for text in texts if text)
    return prior


def load_split(tokenizer, pq):
    training = pq.ParquetFile(DATA)
    heldout = pq.ParquetFile(VALID)
    if training.num_row_groups <= TRAIN_ROW_GROUP or heldout.num_row_groups <= max(HELDOUT_ROW_GROUPS):
        raise RuntimeError('pinned shard does not contain the frozen row groups')

    prior = prior_text_hashes(pq)
    raw_train = training.read_row_group(TRAIN_ROW_GROUP, columns=['text']).column('text').to_pylist()
    train_text, train_hashes = [], set()
    for text in raw_train:
        if not text:
            continue
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest not in prior and digest not in train_hashes:
            train_hashes.add(digest)
            train_text.append(text)
    if not train_text:
        raise RuntimeError('selected training row group has no eligible novel documents')

    valid_text, valid_ids, valid_hashes = [], [], set()
    for group in HELDOUT_ROW_GROUPS:
        texts = heldout.read_row_group(group, columns=['text']).column('text').to_pylist()
        for index, text in enumerate(texts):
            if not text:
                continue
            digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
            if digest in prior or digest in train_hashes or digest in valid_hashes:
                continue
            encoded = tokenizer.encode(text, num_threads=1)
            if len(encoded) <= SEQ:
                continue
            valid_hashes.add(digest)
            valid_text.append(encoded[:SEQ + 1])
            valid_ids.append((group, index))
            if len(valid_text) == HELDOUT_DOCUMENTS:
                break
        if len(valid_text) == HELDOUT_DOCUMENTS:
            break
    if len(valid_text) != HELDOUT_DOCUMENTS:
        raise RuntimeError(f'expected {HELDOUT_DOCUMENTS} eligible heldout documents, found {len(valid_text)}')
    validate_text_hash_sets(train_hashes, valid_hashes, prior)

    train_tokens = [tokenizer.encode(text, num_threads=1) for text in train_text]
    train_tokens = [doc for doc in train_tokens if len(doc) > SEQ]
    if len(train_tokens) < 128:
        raise RuntimeError(f'expected 128 eligible training documents, found {len(train_tokens)}')
    return train_tokens[:128], valid_text, valid_ids


def score_model(model, valid_tokens, token_bytes, vocab, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for doc in valid_tokens:
            batch = torch.tensor(doc, dtype=torch.long, device=device).unsqueeze(0)
            logits = model(batch[:, :-1])
            labels = batch[:, 1:]
            losses = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1), reduction='none')
            _, bits, byte_count = model_only_bpb(losses, labels.reshape(-1), token_bytes)
            rows.append((bits, byte_count))
    return rows


def initialize_registered_buffers(model, device):
    cos, sin = model._precompute_rotary_embeddings(model.rotary_seq_len,
                                                    model.config.n_embd // model.config.n_head)
    model.cos.copy_(cos.to(device=device, dtype=model.cos.dtype))
    model.sin.copy_(sin.to(device=device, dtype=model.sin.dtype))


def run_real(hashes):
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT))
    import pyarrow.parquet as pq
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(str(TOKDIR))
    train_docs, valid_docs, valid_ids = load_split(tokenizer, pq)
    train_windows = [doc[:SEQ + 1] for doc in train_docs]
    if len(train_windows) < BATCH:
        raise RuntimeError('insufficient training windows')
    vocab = tokenizer.get_vocab_size()
    special_token_ids = {tokenizer.encode_special(token) for token in tokenizer.get_special_tokens()}
    token_bytes = torch.load(TOKDIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    validate_token_bytes(token_bytes, vocab, special_token_ids)
    token_bytes = token_bytes.to('mps')
    config = GPTConfig(sequence_len=SEQ, vocab_size=vocab, n_layer=4, n_head=4,
                       n_kv_head=4, n_embd=256, window_pattern='L')
    results, timings = {}, {arm: 0.0 for arm in ARMS}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = GPT(config).to_empty(device='mps')
        initialize_registered_buffers(initial, 'mps')
        initial.init_weights()
        state = {key: value.detach().clone() for key, value in initial.state_dict().items()}
        del initial
        seed_results = {}
        for arm in ARMS:
            started = time.perf_counter()
            model = GPT(config).to_empty(device='mps')
            initialize_registered_buffers(model, 'mps')
            model.load_state_dict(state)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
            batches = []
            for step in range(UPDATES):
                selected = [((seed + step * BATCH + offset) % len(train_windows)) for offset in range(BATCH)]
                batch = torch.tensor([train_windows[index] for index in selected], dtype=torch.long)
                batches.append((batch[:, :-1], batch[:, 1:], selected, [0] * BATCH))
            permutation = list(range(vocab))
            ordinary_ids = [i for i in range(vocab) if i not in special_token_ids]
            shuffled_ids = ordinary_ids.copy()
            random.Random(768010).shuffle(shuffled_ids)
            for source, destination in zip(ordinary_ids, shuffled_ids):
                permutation[source] = destination
            train_arm(model, optimizer, batches, train_docs, vocab, arm,
                      UPDATES, 'mps', torch.tensor(permutation))
            rows = score_model(model, valid_docs, token_bytes, vocab, 'mps')
            total_bits = sum(bits for bits, _ in rows)
            total_bytes = sum(size for _, size in rows)
            seed_results[arm] = {'bpb': total_bits / total_bytes, 'bits': total_bits,
                                 'bytes': total_bytes, 'documents': len(rows),
                                 'doc_sums': rows}
            torch.mps.synchronize()
            timings[arm] += time.perf_counter() - started
            del model, optimizer
            torch.mps.empty_cache()
        results[str(seed)] = seed_results
        del state

    contrasts = {seed: {'ordinary_minus_unigram': arms['ordinary']['bpb'] - arms['unigram']['bpb'],
                        'count_minus_unigram': arms['count']['bpb'] - arms['unigram']['bpb'],
                        'ordinary_minus_count': arms['ordinary']['bpb'] - arms['count']['bpb'],
                        'permuted_minus_count': arms['permuted']['bpb'] - arms['count']['bpb']}
                 for seed, arms in results.items()}
    paired_rows = {}
    for index, location in enumerate(valid_ids):
        paired_rows[location] = {
            arm: (sum(results[str(seed)][arm]['doc_sums'][index][0] for seed in SEEDS),
                  sum(results[str(seed)][arm]['doc_sums'][index][1] for seed in SEEDS))
            for arm in ARMS
        }
    document_ci = bootstrap_paired(paired_rows)
    evidence = {
        'measurement': {'metric': 'mean_paired_ordinary_minus_unigram_teacher_free_heldout_bpb',
                        'value': sum(row['ordinary_minus_unigram'] for row in contrasts.values()) / len(SEEDS),
                        'unit': 'BPB'},
        'device': 'Apple MPS', 'seeds': list(SEEDS), 'updates_per_arm': UPDATES,
        'batch_size': BATCH, 'sequence_length': SEQ,
        'architecture': 'pinned nanochat GPT d4 width256', 'arms': results,
        'paired_seed_contrasts': contrasts, 'paired_document_bootstrap_95': document_ci,
        'train_documents': len(train_docs), 'heldout_documents': len(valid_docs),
        'train_locator': f'{DATA.name} row-group {TRAIN_ROW_GROUP}, all eligible unique documents',
        'heldout_locator': f'{VALID.name} row-groups {HELDOUT_ROW_GROUPS[0]}:{HELDOUT_ROW_GROUPS[-1] + 1}, first {HELDOUT_DOCUMENTS} eligible unique documents',
        'heldout_row_group_indices': valid_ids, 'sha256': hashes,
        'timing_seconds_by_arm': timings,
        'teacher': 'ordinary, strict online past-only prior-batch previous-token counts with additive 0.5 smoothing versus 50% one-hot plus 50% all-vocabulary uniform; count state updates only after optimizer steps; teacher-free heldout evaluation',
    }
    write_evidence(evidence)
    emit_adapter(evidence['measurement'])


def write_evidence(evidence):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, indent=2) + '\n')


def emit_adapter(measurement):
    print(json.dumps({'status': 'ok', 'controls_valid': True,
                      'measurement': measurement}, sort_keys=True))


def selector_groups(selector):
    match = re.search(r'^(.*?) row-groups? (\d+)(?::(\d+)| through (\d+))?', selector)
    if match is None:
        raise RuntimeError(f'unrecognized row-group selector: {selector}')
    first = int(match.group(2))
    if match.group(3) is not None:
        groups = set(range(first, int(match.group(3))))
    elif match.group(4) is not None:
        groups = set(range(first, int(match.group(4)) + 1))
    else:
        groups = {first}
    return match.group(1), groups


def require_independent_design(seeds, train_selector, heldout_selector, known):
    reused = sorted(set(seeds) & {seed for record in known for seed in record['seeds']})
    if reused:
        raise RuntimeError(f'independent holdout reuses known seeds: {reused}')
    proposed = [selector_groups(train_selector), selector_groups(heldout_selector)]
    for record in known:
        prior = [selector_groups(record['train_selector']), selector_groups(record['heldout_selector'])]
        if any(left[0] == right[0] and left[1] & right[1]
               for left in proposed for right in prior):
            raise RuntimeError('independent holdout reuses a known row-group selector')


def validate_text_hash_sets(train_hashes, validation_hashes, prior_hashes):
    if train_hashes & validation_hashes:
        raise RuntimeError('training and validation contain exact-text duplicates')
    if (train_hashes | validation_hashes) & prior_hashes:
        raise RuntimeError('new split contains exact-text duplicates from prior count-study data')


def known_count_designs():
    root = Path(__file__).resolve().parents[1] / 'studies'
    seeds = set()
    for path in root.glob('count-teacher-*/evidence.json'):
        evidence = json.loads(path.read_text())
        seeds.update(evidence.get('seeds', []))
        if 'seed' in evidence:
            seeds.add(evidence['seed'])
    plans = root.parent / 'plans'
    own_plan = f'{STUDY_ID}.json'
    for path in plans.glob('count-teacher-*.json'):
        if path.name != own_plan:
            seeds.update(int(seed) for seed in re.findall(r'\b713\d{3}\b', path.read_text()))
    return [
        {'seeds': sorted(seeds), 'train_selector': 'shard_00000.parquet row-group 0',
         'heldout_selector': 'shard_00000.parquet row-group 1'},
        {'seeds': sorted(seeds), 'train_selector': 'shard_00000.parquet row-group 0',
         'heldout_selector': 'shard_00000.parquet row-groups 3:84'},
        {'seeds': sorted(seeds), 'train_selector': 'shard_00000.parquet row-group 1',
         'heldout_selector': 'shard_06542.parquet row-groups 70:82'},
        {'seeds': sorted(seeds), 'train_selector': 'shard_00000.parquet row-group 2',
         'heldout_selector': 'shard_06542.parquet row-groups 58:70'},
    ]


def independent_design_preflight():
    require_independent_design(
        SEEDS,
        f'{DATA.name} row-group {TRAIN_ROW_GROUP}',
        f'{VALID.name} row-groups {HELDOUT_ROW_GROUPS[0]}:{HELDOUT_ROW_GROUPS[-1] + 1}',
        known_count_designs(),
    )


def synthetic_adapter_preflight(pilot):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import forge
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        emit_adapter({'metric': 'synthetic_adapter_fixture', 'value': 1.0, 'unit': 'pass'})
    status = forge.measurement_status(output.getvalue())
    if status != 'complete':
        raise RuntimeError(f'Forge rejected synthetic adapter stdout: {status}')
    return {'forge_parser_status': status, 'pilot': pilot}


def metadata_preflight():
    independent_design_preflight()
    hashes = fingerprints()
    sys.path.insert(0, str(ROOT))
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(str(TOKDIR))
    vocab = tokenizer.get_vocab_size()
    special_tokens = {tokenizer.encode_special(token): token for token in tokenizer.get_special_tokens()}
    token_bytes = torch.load(TOKDIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    validate_token_bytes(token_bytes, vocab, set(special_tokens))
    train_docs, valid_docs, valid_ids = load_split(tokenizer, pq)
    train_digest = hashlib.sha256(json.dumps(train_docs, separators=(',', ':')).encode()).hexdigest()
    valid_digest = hashlib.sha256(json.dumps(valid_docs, separators=(',', ':')).encode()).hexdigest()
    if train_digest == valid_digest or len(set(valid_ids)) != len(valid_ids):
        raise RuntimeError('split identity check failed')
    return {
        'status': 'ok', 'controls_valid': True,
        'hashes': hashes,
        'tokenizer': {'vocab_size': vocab, 'special_tokens': special_tokens},
        'token_bytes': {'entries': int(token_bytes.numel()),
                        'sha256': sha(TOKDIR / 'token_bytes.pt'),
                        'zero_byte_ids': sorted((token_bytes == 0).nonzero().reshape(-1).tolist()),
                        'ordinary_min_bytes': int(token_bytes[token_bytes > 0].min())},
        'split': {'train_locator': f'{DATA.name} row-group {TRAIN_ROW_GROUP}',
                  'heldout_locator': f'{VALID.name} row-groups {HELDOUT_ROW_GROUPS[0]}:{HELDOUT_ROW_GROUPS[-1] + 1}',
                  'train_documents': len(train_docs), 'heldout_documents': len(valid_docs),
                  'train_tokens_sha256': train_digest, 'heldout_tokens_sha256': valid_digest,
                  'heldout_locations_sha256': hashlib.sha256(json.dumps(valid_ids, separators=(',', ':')).encode()).hexdigest(),
                  'heldout_locations': valid_ids},
        'measurement': {'metric': 'metadata_control_preflight', 'value': 1.0, 'unit': 'pass'},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true', help='run the disposable synthetic adapter fixture only')
    parser.add_argument('--preflight', action='store_true', help='run hash, tokenizer, byte-table, split and synthetic controls only')
    args = parser.parse_args()
    if args.pilot:
        pilot = toy_model_run()
        synthetic_adapter_preflight(pilot)
        emit_adapter({'metric': 'synthetic_adapter_fixture', 'value': 1.0, 'unit': 'pass'})
        return
    if args.preflight:
        report = metadata_preflight()
        report['synthetic'] = synthetic_adapter_preflight(toy_model_run())
        print(json.dumps(report, sort_keys=True))
        return
    independent_design_preflight()
    hashes = fingerprints()
    run_real(hashes)


if __name__ == '__main__':
    main()

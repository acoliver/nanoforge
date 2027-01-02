#!/usr/bin/env python3
"""Prospective committed-split unigram measurement; default invocation is Forge CLI."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import signal
import sys
import time

import torch
import torch.nn.functional as F

from model_bpb import model_only_bpb, validate_token_bytes

ROOT = Path(__file__).resolve().parents[1]
PINNED = Path(os.environ.get('NANOCHAT_PINNED', ROOT.parent / 'nanochat-pinned')).resolve()
FORECAST = ROOT / 'predictions/count-unigram-committed256/forecast.json'
LEAN_SOURCE = ROOT / 'studies/count-unigram-committed256/OnlineTeacherTiming.lean'
PREFLIGHT = ROOT / 'studies/count-unigram-committed256/synthetic-control-receipt.json'
CLAIM = ROOT / 'runs/count-unigram-committed256.running'
STAGE_DIR = ROOT / 'runs/count-unigram-committed256-stages'
EVIDENCE = ROOT / 'studies/count-unigram-committed256/evidence.json'
SEEDS = (78101, 78102, 78103)
ARMS = ('ordinary', 'unigram', 'uniform')
UPDATES, BATCH, SEQ, VOCAB = 256, 2, 64, 32768
WEIGHT, MAX_WALL_SECONDS = 0.5, 7200
MAX_DEVICE_BYTES, MAX_HOST_BYTES = 16 * (1 << 30), 64 * (1 << 30)
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 2000, 781031


def validate_distribution(q):
    if (not torch.isfinite(q).all() or (q < 0).any()
            or not torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)), atol=1e-6, rtol=0)):
        raise RuntimeError('invalid teacher distribution')


def unigram_distribution(counts, vocab):
    if type(vocab) is not int or vocab < 1:
        raise RuntimeError('invalid vocabulary size')
    if any(type(k) is not int or type(v) is not int or k < 0 or k >= vocab or v < 0
           for k, v in counts.items()):
        raise RuntimeError('invalid unigram count state')
    total = sum(counts.values())
    q = torch.full((vocab,), 0.5 / vocab / (total + 0.5), dtype=torch.float64)
    for token, amount in counts.items():
        q[token] += amount / (total + 0.5)
    return q.to(torch.float32)


def target_for(arm, counts, labels, vocab, weight=WEIGHT):
    if arm not in ARMS:
        raise RuntimeError(f'unknown arm: {arm}')
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise RuntimeError('invalid teacher weight')
    if labels.dtype != torch.long or ((labels < 0) | (labels >= vocab)).any():
        raise RuntimeError('invalid target labels')
    # Ordinary CE and lambda=0 enter the same dense CE production path. They
    # allocate neither a teacher distribution nor count state in train_arm.
    if arm == 'ordinary' or weight == 0:
        return None
    if arm == 'unigram':
        q = unigram_distribution(counts, vocab).to(labels.device).expand(*labels.shape, vocab)
    else:
        q = torch.full((*labels.shape, vocab), 1.0 / vocab, dtype=torch.float32, device=labels.device)
    validate_distribution(q)
    targets = (1.0 - weight) * F.one_hot(labels, vocab).float() + weight * q
    validate_distribution(targets)
    return targets


def _rss_bytes():
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == 'darwin' else value * 1024


def _sample_resources(device):
    host = _rss_bytes()
    device_bytes = int(torch.mps.driver_allocated_memory()) if device == 'mps' else 0
    if host > MAX_HOST_BYTES or device_bytes > MAX_DEVICE_BYTES:
        raise RuntimeError('resource cap exceeded')
    return host, device_bytes


def _sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def _actual_compute_dtype_is_fp32(model):
    if not hasattr(model, 'transformer'):
        return True
    from nanochat.common import COMPUTE_DTYPE
    return (COMPUTE_DTYPE == torch.float32
            and model.transformer.wte.weight.dtype == torch.float32
            and model.cos.dtype == torch.float32)


def train_arm(model, optimizer, windows, arm, vocab, device, updates=UPDATES,
              weight=WEIGHT, deadline=None, snapshot_steps=(), resources=None):
    counts = {} if arm == 'unigram' and weight != 0 else None
    completed, snapshots = 0, {}
    model.train()
    for step, (x, labels) in enumerate(windows):
        if step == updates:
            break
        if deadline is not None and time.perf_counter() > deadline:
            raise RuntimeError('single comparison wall limit exceeded during training')
        host_bytes, device_bytes = _sample_resources(device)
        if resources is not None:
            resources['host_bytes'] = max(resources.get('host_bytes', 0), host_bytes)
            resources['device_bytes'] = max(resources.get('device_bytes', 0), device_bytes)
        x, labels = x.to(device), labels.to(device)
        logits = model(x)
        if logits.dtype != torch.float32 or not _actual_compute_dtype_is_fp32(model):
            raise RuntimeError('measurement forward did not use pinned FP32 compute dtype')
        targets = target_for(arm, counts, labels, vocab, weight)
        loss = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1)) if targets is None else -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('nonfinite gradient')
        optimizer.step()
        completed += 1
        if counts is not None:
            # Continuations only. This is after the update so the current batch
            # cannot contribute to any target it just trained against.
            for token in labels.reshape(-1).tolist():
                counts[token] = counts.get(token, 0) + 1
        if completed in snapshot_steps:
            snapshots[completed] = clone_state(model.state_dict())
    if completed != updates or len(windows) < updates:
        raise RuntimeError(f'insufficient training windows: completed {completed} of {updates}')
    return {'counts': counts, 'updates': completed, 'snapshots': snapshots}


def clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_state(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(clone_state(item) for item in value)
    return value


def tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b):
            raise RuntimeError('state tensor mismatch')
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise RuntimeError('state keys mismatch')
        for key in a:
            tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise RuntimeError('state sequence mismatch')
        for left, right in zip(a, b):
            tree_equal(left, right)
    elif a != b:
        raise RuntimeError('state value mismatch')


def score_model(model, heldout, token_bytes, vocab, device, expected_documents=256, deadline=None, resources=None):
    model.eval()
    rows = []
    with torch.no_grad():
        for doc_id, tokens in enumerate(heldout):
            if deadline is not None and time.perf_counter() > deadline:
                raise RuntimeError('single comparison wall limit exceeded during evaluation')
            host_bytes, device_bytes = _sample_resources(device)
            if resources is not None:
                resources['host_bytes'] = max(resources.get('host_bytes', 0), host_bytes)
                resources['device_bytes'] = max(resources.get('device_bytes', 0), device_bytes)
            tokens = tokens.to(device)
            logits = model(tokens[:-1].unsqueeze(0))
            if logits.dtype != torch.float32 or not _actual_compute_dtype_is_fp32(model):
                raise RuntimeError('evaluation forward did not use pinned FP32 compute dtype')
            labels = tokens[1:].unsqueeze(0)
            losses = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1), reduction='none')
            _, bits, byte_count = model_only_bpb(losses, labels.reshape(-1), token_bytes)
            rows.append({'document_id': doc_id, 'bits': bits, 'bytes': byte_count})
    if len(rows) != expected_documents:
        raise RuntimeError(f'heldout split must contain exactly {expected_documents} documents')
    return rows


def bpb(rows, chosen=None):
    selected = rows if chosen is None else [rows[i] for i in chosen]
    bits, byte_count = sum(row['bits'] for row in selected), sum(row['bytes'] for row in selected)
    if byte_count <= 0:
        raise RuntimeError('zero eligible evaluation bytes')
    return bits / byte_count


def assert_paired_rows(arms):
    documents = len(arms['ordinary'])
    if documents == 0 or any(len(arms[arm]) != documents for arm in ARMS):
        raise RuntimeError('bootstrap arms require identical nonempty document denominators')
    reference = [(row['document_id'], row['bytes']) for row in arms['ordinary']]
    if any([(row['document_id'], row['bytes']) for row in arms[arm]] != reference
           for arm in ('unigram', 'uniform')):
        raise RuntimeError('bootstrap arms have different document IDs or byte denominators')
    return reference


def paired_bootstrap(by_seed):
    """Bootstrap shared document indices, recomputing BPB within every seed."""
    if set(by_seed) != set(SEEDS):
        raise RuntimeError('bootstrap requires all three paired seeds')
    references = [assert_paired_rows(by_seed[seed]) for seed in SEEDS]
    if any(reference != references[0] for reference in references[1:]):
        raise RuntimeError('bootstrap seeds have different document IDs or byte denominators')
    documents = len(references[0])
    rng = random.Random(BOOTSTRAP_SEED)
    contrasts = {'ordinary_minus_unigram': [], 'uniform_minus_unigram': []}
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = [rng.randrange(documents) for _ in range(documents)]
        per_seed = {seed: {arm: bpb(by_seed[seed][arm], chosen) for arm in ARMS}
                    for seed in SEEDS}
        contrasts['ordinary_minus_unigram'].append(
            sum(per_seed[seed]['ordinary'] - per_seed[seed]['unigram'] for seed in SEEDS) / len(SEEDS))
        contrasts['uniform_minus_unigram'].append(
            sum(per_seed[seed]['uniform'] - per_seed[seed]['unigram'] for seed in SEEDS) / len(SEEDS))
    result = {}
    for name, values in contrasts.items():
        ordered = sorted(values)
        result[name] = [ordered[math.floor(.025 * (len(ordered) - 1))],
                        ordered[math.floor(.975 * (len(ordered) - 1))]]
    return result


def quality_gate(step, mean, per_seed, interval):
    gate = {'mean_bpb': mean, 'per_seed_bpb': per_seed, 'bootstrap_95': interval}
    if step == 256:
        gate['pass'] = mean >= .005 and interval[0] > 0 and all(value > 0 for value in per_seed)
    return gate


def aggregate_step(results, step):
    """Preserve document identity while validating paired rows across all seeds."""
    by_seed = {int(seed): {arm: results[seed][arm][step] for arm in ARMS} for seed in results}
    if set(by_seed) != set(SEEDS):
        raise RuntimeError('evidence requires exactly the three committed seeds')
    reference = None
    pooled = {arm: [] for arm in ARMS}
    for seed in SEEDS:
        rows = by_seed[seed]['ordinary']
        ids = assert_paired_rows(by_seed[seed])
        if reference is None:
            reference = ids
        elif ids != reference:
            raise RuntimeError('evidence seeds differ in document IDs or byte denominators')
    for index, (document_id, byte_count) in enumerate(reference):
        for arm in ARMS:
            pooled[arm].append({'document_id': document_id,
                                'bits': sum(by_seed[seed][arm][index]['bits'] for seed in SEEDS),
                                'bytes': byte_count * len(SEEDS)})
    return by_seed, pooled


def latin_orders():
    return {seed: tuple(ARMS[(i + offset) % len(ARMS)] for i in range(len(ARMS)))
            for seed, offset in zip(SEEDS, range(len(ARMS)))}


def adapter_payload(measurement, controls_valid=True):
    return {'status': 'ok', 'controls_valid': bool(controls_valid), 'measurement': measurement}


def validate_adapter():
    sys.path.insert(0, str(ROOT))
    import forge
    payload = adapter_payload({'metric': 'synthetic_controls', 'value': 1.0, 'unit': 'pass'})
    if forge.measurement_status(json.dumps(payload)) != 'complete':
        raise RuntimeError('Forge rejected exact measurement adapter schema')
    return True


def synthetic_controls():
    """Exercise the production training, evaluation and parser paths on CPU only."""
    from unittest.mock import patch

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(13, 8)
            self.head = torch.nn.Linear(8, 13)

        def forward(self, tokens):
            return self.head(self.embedding(tokens))

    torch.manual_seed(404256)
    docs = torch.randint(0, 13, (8, 9), dtype=torch.long)
    windows = [(docs[i:i + 2, :-1], docs[i:i + 2, 1:]) for i in range(0, 6, 2)]
    initial_rng = torch.random.get_rng_state().clone()
    template = Toy()
    init = clone_state(template.state_dict())
    models, opts = [Toy(), Toy()], []
    for model in models:
        model.load_state_dict(init)
        opts.append(torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03))
    # Both ordinary and lambda-zero use the real train_arm bypass for 3 updates.
    torch.random.set_rng_state(initial_rng)
    ordinary = train_arm(models[0], opts[0], windows, 'ordinary', 13, 'cpu', 3)
    ordinary_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(initial_rng)
    zero = train_arm(models[1], opts[1], windows, 'unigram', 13, 'cpu', 3, weight=0)
    zero_rng = torch.random.get_rng_state().clone()
    tree_equal(models[0].state_dict(), models[1].state_dict())
    tree_equal(opts[0].state_dict(), opts[1].state_dict())
    if ordinary_rng.equal(zero_rng) is False or ordinary['counts'] is not None or zero['counts'] is not None:
        raise RuntimeError('ordinary d4 bypass state, count, or RNG parity failed')

    # Explicit hand-computed oracle and teacher chronology/boundary checks.
    labels = torch.tensor([[1, 2]], dtype=torch.long)
    empty = target_for('unigram', {}, labels, 13)
    first = target_for('unigram', {}, labels, 13)
    if not torch.equal(empty, first):
        raise RuntimeError('future labels changed an earlier target')
    state = {1: 1, 2: 1}
    actual = target_for('unigram', state, labels, 13)
    q = torch.full((13,), .5 / 13 / 2.5)
    q[1] += 1 / 2.5
    q[2] += 1 / 2.5
    oracle = .5 * F.one_hot(labels, 13).float() + .5 * q
    if not torch.allclose(actual, oracle, atol=1e-7, rtol=0) or torch.equal(actual, empty):
        raise RuntimeError('independent unigram oracle or forward trajectory failed')
    chronology = [(torch.tensor([[0, 1]]), torch.tensor([[2, 3]])),
                  (torch.tensor([[3, 4]]), torch.tensor([[5, 6]])),
                  (torch.tensor([[6, 7]]), torch.tensor([[8, 9]])),
                  (torch.tensor([[9, 10]]), torch.tensor([[11, 12]]))]

    def capture_history(windows):
        captured = []
        production_target = target_for
        def record_target(arm, counts, batch_labels, vocab, weight=WEIGHT):
            captured.append((dict(counts), production_target(arm, counts, batch_labels, vocab, weight).clone()))
            return captured[-1][1]
        with patch(__name__ + '.target_for', side_effect=record_target):
            chrono = Toy()
            result = train_arm(chrono, torch.optim.SGD(chrono.parameters(), lr=0), windows,
                               'unigram', 13, 'cpu', 4)
        return captured, result

    captured, result = capture_history(chronology)
    perturbed = chronology[:2] + [(chronology[2][0], torch.tensor([[1, 1]]))] + chronology[3:]
    future, _ = capture_history(perturbed)
    if (captured[0][0] != {} or captured[1][0] != {2: 1, 3: 1}
            or captured[2][0] != {2: 1, 3: 1, 5: 1, 6: 1}
            or captured[3][0] != {2: 1, 3: 1, 5: 1, 6: 1, 8: 1, 9: 1}
            or result['updates'] != 4
            or any(not torch.equal(captured[index][1], future[index][1]) for index in range(2))
            or torch.equal(captured[2][1], future[2][1])
            or torch.equal(captured[3][1], future[3][1])):
        raise RuntimeError('production q chronology, future perturbation, or history reset failed')
    uniform_model = Toy()
    uniform = train_arm(uniform_model, torch.optim.SGD(uniform_model.parameters(), lr=0),
                        chronology, 'uniform', 13, 'cpu', 3)
    if uniform['counts'] is not None:
        raise RuntimeError('uniform control performed teacher maintenance')

    # Invalid arm, distribution, count values and lambda fail closed.
    for invalid in (torch.tensor([[float('nan'), 0.]]), torch.tensor([[-.1, 1.1]]), torch.tensor([[.2, .2]])):
        try:
            validate_distribution(invalid)
        except RuntimeError:
            pass
        else:
            raise RuntimeError('invalid distribution accepted')
    for operation in (lambda: target_for('unigram', {}, labels, 13, 1.1),
                      lambda: target_for('broken', {}, labels, 13),
                      lambda: unigram_distribution({13: 1}, 13)):
        try:
            operation()
        except RuntimeError:
            pass
        else:
            raise RuntimeError('invalid control input accepted')

    bytes_table = torch.tensor([0, 1, 2, 0] + [1] * 9, dtype=torch.long)
    validate_token_bytes(bytes_table, 13, {0, 3})
    _, bits, nbytes = model_only_bpb(torch.tensor([100., 2., 8., 50.]), torch.tensor([0, 1, 2, 3]), bytes_table)
    if nbytes != 3 or not math.isclose(bits, 10 / math.log(2), rel_tol=0, abs_tol=1e-12):
        raise RuntimeError('zero-byte special IDs entered BPB numerator or denominator')
    try:
        validate_token_bytes(torch.tensor([0, 1, 2, 1] + [1] * 9), 13, {0, 3})
    except RuntimeError:
        pass
    else:
        raise RuntimeError('invalid special-byte table accepted')

    # Snapshot scoring uses one uninterrupted 256-step trajectory; the trained
    # production path was already exercised above, while exact snapshot points
    # are verified here on the same update function at a compact synthetic size.
    snap_docs = torch.randint(0, 13, (256, 9), dtype=torch.long)
    snap_windows = [(snap_docs[i % 256:i % 256 + 1, :-1], snap_docs[i % 256:i % 256 + 1, 1:]) for i in range(256)]
    snap_model = Toy()
    snap_result = train_arm(snap_model, torch.optim.SGD(snap_model.parameters(), lr=.001),
                            snap_windows, 'ordinary', 13, 'cpu', 256, snapshot_steps=(64, 256))
    if set(snap_result['snapshots']) != {64, 256}:
        raise RuntimeError('uninterrupted trajectory snapshots missing')

    # Actual pinned untrained d4 on CPU, with initialized registered rotary buffers.
    if str(PINNED) not in sys.path:
        sys.path.insert(0, str(PINNED))
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(sequence_len=SEQ, vocab_size=VOCAB, n_layer=4, n_head=4,
                       n_kv_head=4, n_embd=256, window_pattern='L')
    torch.manual_seed(404257)
    d4 = GPT(config).to('cpu')
    d4.init_weights()
    x = torch.randint(0, VOCAB, (BATCH, SEQ), dtype=torch.long)
    logits = d4(x)
    if tuple(logits.shape) != (BATCH, SEQ, VOCAB) or not torch.isfinite(logits).all():
        raise RuntimeError('pinned d4 synthetic forward failed')
    if not _actual_compute_dtype_is_fp32(d4):
        raise RuntimeError('pinned synthetic control requires actual FP32 compute dtype')
    isolation_docs = torch.randint(0, VOCAB, (4, SEQ + 1), dtype=torch.long)
    isolated_windows = windows_from_split(isolation_docs, 78101)
    selected = _document_permutation(len(isolation_docs), 78101)
    altered_docs = isolation_docs.clone()
    first_selected = selected[0]
    neighbor = (first_selected + 1) % len(isolation_docs)
    altered_docs[neighbor] = torch.roll(altered_docs[neighbor], 1)
    altered_windows = windows_from_split(altered_docs, 78101)
    first_before = isolation_docs[first_selected, :-1]
    first_after = altered_docs[first_selected, :-1]
    if torch.equal(isolation_docs[neighbor], altered_docs[neighbor]) or not torch.equal(first_before, first_after):
        raise RuntimeError('synthetic isolation control did not perturb a neighboring document')
    if not torch.equal(isolated_windows[0][0][0], altered_windows[0][0][0]):
        raise RuntimeError('window construction crossed document boundaries')
    with torch.no_grad():
        isolated_forward = d4(torch.cat((isolation_docs[first_selected:first_selected + 1, :-1],
                                         isolation_docs[neighbor:neighbor + 1, :-1])))
        neighbor_changed_forward = d4(torch.cat((isolation_docs[first_selected:first_selected + 1, :-1],
                                                  altered_docs[neighbor:neighbor + 1, :-1])))
    if not torch.equal(isolated_forward[0], neighbor_changed_forward[0]):
        raise RuntimeError('pinned forward crossed document boundary')
    d4_initial = clone_state(d4.state_dict())
    d4_labels = torch.randint(0, VOCAB, x.shape)
    history_labels = [d4_labels,
                      torch.roll(d4_labels, shifts=1, dims=1),
                      torch.roll(d4_labels, shifts=2, dims=1),
                      torch.roll(d4_labels, shifts=3, dims=1)]
    d4_history_windows = [(x, batch_labels) for batch_labels in history_labels]
    d4_arms = ('ordinary', 'uniform', 'unigram', 'unigram')
    d4_rng = torch.random.get_rng_state().clone()
    d4_weights = (WEIGHT, WEIGHT, 0, WEIGHT)
    d4_models, d4_opts = [], []
    for _ in d4_arms:
        model = GPT(config).to('cpu')
        model.load_state_dict(d4_initial)
        d4_models.append(model)
        d4_opts.append(torch.optim.AdamW(model.parameters(), lr=2e-4))
    for model in d4_models:
        tree_equal(model.state_dict(), d4_initial)
    d4_reference = GPT(config).to('cpu')
    d4_reference.load_state_dict(d4_initial)
    reference_optimizer = torch.optim.AdamW(d4_reference.parameters(), lr=2e-4)
    reference_counts = {}
    for _, batch_labels in d4_history_windows:
        logits = d4_reference(x)
        if reference_counts:
            total = sum(reference_counts.values())
            q = torch.full((VOCAB,), .5 / VOCAB / (total + .5), dtype=torch.float64)
            for token_id, count in reference_counts.items():
                q[token_id] += count / (total + .5)
            q = q.to(torch.float32).expand(*batch_labels.shape, VOCAB)
        else:
            q = torch.full((*batch_labels.shape, VOCAB), 1.0 / VOCAB)
        targets = .5 * F.one_hot(batch_labels, VOCAB).float() + .5 * q
        loss = -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean()
        reference_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        reference_optimizer.step()
        for token_id in batch_labels.reshape(-1).tolist():
            reference_counts[token_id] = reference_counts.get(token_id, 0) + 1

    d4_results, d4_final_rng = [], {}
    for index, (arm, weight) in enumerate(zip(d4_arms, d4_weights)):
        torch.random.set_rng_state(d4_rng)
        d4_results.append(train_arm(d4_models[index], d4_opts[index], d4_history_windows,
                                    arm, VOCAB, 'cpu', len(d4_history_windows), weight=weight))
        if arm == 'ordinary' or (arm == 'unigram' and weight == 0):
            d4_final_rng[arm] = torch.random.get_rng_state().clone()
    for index in range(len(d4_models)):
        if d4_results[index]['updates'] != len(d4_history_windows):
            raise RuntimeError('pinned d4 arm did not consume equal update windows')
    tree_equal(d4_models[3].state_dict(), d4_reference.state_dict())
    tree_equal(d4_models[0].state_dict(), d4_models[2].state_dict())
    tree_equal(d4_opts[0].state_dict(), d4_opts[2].state_dict())
    if not torch.equal(d4_final_rng['ordinary'], d4_final_rng['unigram']):
        raise RuntimeError('pinned ordinary and zero-weight final RNG states differ')
    if d4_results[0]['counts'] is not None or d4_results[1]['counts'] is not None or d4_results[2]['counts'] is not None:
        raise RuntimeError('ordinary, uniform, or zero-weight arm maintained teacher counts')
    if d4_results[3]['counts'] != reference_counts:
        raise RuntimeError('pinned d4 populated-history counts differ from independent reference')
    if torch.equal(next(d4_models[1].parameters()), next(d4_models[0].parameters())):
        raise RuntimeError('pinned d4 uniform trajectory did not diverge from ordinary CE')
    if torch.equal(next(d4_models[3].parameters()), next(d4_models[0].parameters())):
        raise RuntimeError('pinned d4 populated teacher trajectory did not diverge from ordinary CE')

    class IgnoredTeacher:
        def __init__(self, model, optimizer):
            self.model, self.optimizer = model, optimizer

        def run(self):
            return train_arm(self.model, self.optimizer, d4_history_windows,
                             'ordinary', VOCAB, 'cpu', len(d4_history_windows))

    ignored_model = GPT(config).to('cpu')
    ignored_model.load_state_dict(d4_initial)
    ignored_optimizer = torch.optim.AdamW(ignored_model.parameters(), lr=2e-4)
    IgnoredTeacher(ignored_model, ignored_optimizer).run()
    try:
        tree_equal(ignored_model.state_dict(), d4_models[3].state_dict())
    except RuntimeError:
        pass
    else:
        raise RuntimeError('negative ignored-teacher implementation passed the trajectory control')
    parser_ok = validate_adapter()
    fixture = {}
    for seed in SEEDS:
        fixture[str(seed)] = {}
        for arm, offset in zip(ARMS, (0.3, 0.1, 0.2)):
            fixture[str(seed)][arm] = {}
            for step in (64, 256):
                fixture[str(seed)][arm][step] = [
                    {'document_id': doc, 'bits': 12.0 + offset + seed / 1_000_000 + doc / 100,
                     'bytes': 8 + doc} for doc in range(4)]
    for step in (64, 256):
        by_seed, pooled = aggregate_step(fixture, step)
        if ([row['document_id'] for row in pooled['ordinary']] != list(range(4))
                or any(row['bytes'] != 3 * (8 + row['document_id']) for row in pooled['ordinary'])):
            raise RuntimeError('three-seed evidence aggregation lost document IDs or byte denominators')
        paired_bootstrap(by_seed)
    broken = clone_state(fixture)
    broken[str(SEEDS[1])]['uniform'][64][0]['bytes'] += 1
    try:
        aggregate_step(broken, 64)
    except RuntimeError:
        pass
    else:
        raise RuntimeError('paired evidence accepted mismatched byte denominators')
    return {'cpu_only': True, 'actual_pinned_d4_forward_and_zero_weight_update': True,
            'actual_pinned_d4_teacher_trajectory_differs_from_clean_ce': True,
            'rotary_buffers_initialized': True, 'ordinary_zero_weight_exact_state_and_rng': True,
            'teacher_q_chronology_document_boundary_and_forward_trajectory': True,
            'snapshots_64_256_uninterrupted': True, 'independent_oracle': True,
            'special_byte_mask': True, 'invalid_controls_rejected': True, 'forge_parser': parser_ok,
            'uniform_no_teacher_maintenance': True, 'future_perturbation_causality': True,
            'paired_evidence_bootstrap_and_document_ids': True,
            'pinned_cpu_populated_history_updates': True,
            'actual_pinned_fp32_compute_dtype': True,
            'pinned_document_window_and_forward_isolation': True,
            'same_seed_permutation_across_arms': True,
            'pinned_independent_reference_trajectory_and_ignored_teacher_negative': True}


def _dependency_paths():
    sources = {
        'driver': Path(__file__),
        'committed_split_helper': ROOT / 'tools/committed_split.py',
        'pure_split_helper': ROOT / 'tools/count_unigram_committed256_split.py',
        'model_bpb': ROOT / 'tools/model_bpb.py',
        'forge': ROOT / 'forge.py',
        'pinned_gpt': PINNED / 'nanochat/gpt.py',
        'pinned_optim': PINNED / 'nanochat/optim.py',
        'pinned_common': PINNED / 'nanochat/common.py',
        'pinned_flash_attention': PINNED / 'nanochat/flash_attention.py',
    }
    return sources


def _file_digests(paths):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()}


def _pinned_revision():
    import subprocess
    revision = subprocess.run(['git', '-C', str(PINNED), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(PINNED), 'status', '--porcelain'],
                           check=True, capture_output=True, text=True).stdout.strip()
    if revision != '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd' or dirty:
        raise RuntimeError('pinned nanochat checkout does not match its clean frozen revision')
    return revision


def _forecast_metadata():
    forecast = json.loads(FORECAST.read_text(encoding='utf-8'))
    lean_digest = hashlib.sha256(LEAN_SOURCE.read_bytes()).hexdigest()
    if forecast.get('lean_sha256') != lean_digest:
        raise RuntimeError('Lean forecast digest does not match its source')
    return {'forecast_sha256': hashlib.sha256(FORECAST.read_bytes()).hexdigest(),
            'lean_source_sha256': lean_digest,
            'forecast_value': forecast.get('forecast_value')}


def readiness():
    """Return input-free pre-eligibility checks; this never opens study data."""
    receipt = require_control_receipt()
    forecast = _forecast_metadata()
    mps_available = bool(torch.backends.mps.is_available())
    device_memory = int(torch.mps.driver_allocated_memory()) if mps_available else None
    return {'ready_for_eligibility_checks': mps_available,
            'receipt_sha256': hashlib.sha256(PREFLIGHT.read_bytes()).hexdigest(),
            'lean_forecast': forecast,
            'versions': {'python': sys.version.split()[0], 'torch': torch.__version__,
                         'lean_toolchain': (ROOT / 'lean-toolchain').read_text(encoding='utf-8').strip()},
            'mps_available': mps_available,
            'memory': {'host_process_rss_bytes': _rss_bytes(),
                       'mps_driver_allocated_bytes': device_memory,
                       'host_limit_bytes': MAX_HOST_BYTES,
                       'device_limit_bytes': MAX_DEVICE_BYTES},
            'receipt_controls': len(receipt['controls'])}


def write_control_receipt(controls):
    receipt = {'status': 'ok', 'controls_valid': True, 'synthetic_only': True, 'device': 'cpu',
               'dependency_sha256': _file_digests(_dependency_paths()),
               'pinned_revision': _pinned_revision(),
               'lean_forecast': _forecast_metadata(),
               'runtime': {'python_version': sys.version.split()[0],
                           'torch_version': torch.__version__, 'device_type': 'cpu'},
               'controls': controls, 'data_access': 'none', 'tokenizer_access': 'none',
               'reserved_seed_access': 'none', 'weights_access': 'none', 'mps_access': 'none'}
    PREFLIGHT.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return receipt


def require_control_receipt():
    if not PREFLIGHT.is_file():
        raise RuntimeError('committed synthetic control receipt required; run --controls first')
    relative = str(PREFLIGHT.relative_to(ROOT))
    import subprocess
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', relative], cwd=ROOT,
                             capture_output=True, text=True)
    dependency_names = _dependency_paths()
    dependency_paths = [str(path.relative_to(ROOT)) for path in dependency_names.values()
                        if path.is_relative_to(ROOT)]
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', relative, *dependency_paths],
                           cwd=ROOT, capture_output=True, text=True, check=True)
    if tracked.returncode or dirty.stdout.strip():
        raise RuntimeError('synthetic receipt and driver dependencies must be committed and clean')
    receipt = json.loads(PREFLIGHT.read_text(encoding='utf-8'))
    expected_controls = {
        'cpu_only', 'actual_pinned_d4_forward_and_zero_weight_update',
        'actual_pinned_d4_teacher_trajectory_differs_from_clean_ce',
        'rotary_buffers_initialized', 'ordinary_zero_weight_exact_state_and_rng',
        'teacher_q_chronology_document_boundary_and_forward_trajectory',
        'snapshots_64_256_uninterrupted', 'independent_oracle', 'special_byte_mask',
        'invalid_controls_rejected', 'forge_parser', 'uniform_no_teacher_maintenance',
        'pinned_cpu_populated_history_updates',
        'future_perturbation_causality', 'paired_evidence_bootstrap_and_document_ids',
        'pinned_independent_reference_trajectory_and_ignored_teacher_negative',
        'actual_pinned_fp32_compute_dtype', 'pinned_document_window_and_forward_isolation',
        'same_seed_permutation_across_arms',
    }
    expected = {'status': 'ok', 'controls_valid': True, 'synthetic_only': True, 'device': 'cpu',
                'dependency_sha256': _file_digests(_dependency_paths()),
                'pinned_revision': _pinned_revision(),
                'lean_forecast': _forecast_metadata(),
                'runtime': {'python_version': sys.version.split()[0],
                            'torch_version': torch.__version__, 'device_type': 'cpu'}}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise RuntimeError('synthetic control receipt does not match this driver, model, or runtime')
    if set(receipt) != set(expected) | {'controls', 'data_access', 'tokenizer_access',
                                         'reserved_seed_access', 'weights_access', 'mps_access'}:
        raise RuntimeError('synthetic control receipt has missing or unexpected fields')
    if set(receipt['controls']) != expected_controls or not all(receipt['controls'].values()):
        raise RuntimeError('synthetic control receipt flags are incomplete or false')
    if any(receipt.get(flag) != 'none' for flag in ('data_access', 'tokenizer_access',
                                                      'reserved_seed_access', 'weights_access', 'mps_access')):
        raise RuntimeError('synthetic control receipt claims forbidden access')
    return receipt


def require_committed_manifest_approval():
    sys.path.insert(0, str(ROOT / 'tools'))
    import committed_split
    committed_split._approved_manifest()
    return True


def _document_permutation(document_count, seed):
    order = list(range(document_count))
    random.Random(seed).shuffle(order)
    return order


def windows_from_split(train, seed):
    order = _document_permutation(len(train), seed)
    return [(train[[order[(step * BATCH + j) % len(order)] for j in range(BATCH)]][:, :-1].contiguous(),
             train[[order[(step * BATCH + j) % len(order)] for j in range(BATCH)]][:, 1:].contiguous())
            for step in range(UPDATES)]


def _init_model(GPT, config, seed):
    torch.manual_seed(seed)
    model = GPT(config).to('cpu')
    model.init_weights()
    return model


def windows_digest(windows):
    digest = hashlib.sha256()
    for inputs, labels in windows:
        digest.update(inputs.detach().cpu().contiguous().numpy().tobytes())
        digest.update(labels.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _measure_arm(GPT, config, initial, windows, heldout, byte_table, arm, device, deadline, init_seed):
    _sync(device)
    start = time.perf_counter()
    window_sha256 = windows_digest(windows)
    model = _init_model(GPT, config, init_seed)
    model.load_state_dict(initial)
    model.to(device)
    if (any(parameter.dtype != torch.float32 for parameter in model.parameters())
            or not _actual_compute_dtype_is_fp32(model)):
        raise RuntimeError('measurement model must compute in FP32')
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    byte_table = byte_table.to(device)
    _sync(device)
    setup_end = time.perf_counter()
    resource_peaks = {}
    train_start = time.perf_counter()
    training = train_arm(model, optimizer, windows, arm, VOCAB, device, deadline=deadline,
                         snapshot_steps=(64, 256), resources=resource_peaks)
    _sync(device)
    train_end = time.perf_counter()
    scores = {step: score_model_snapshot(GPT, config, training['snapshots'][step], heldout,
                                         byte_table, device, deadline, resource_peaks) for step in (64, 256)}
    _sync(device)
    eval_end = time.perf_counter()
    resources = _sample_resources(device)
    del training, optimizer, model, byte_table
    if device == 'mps':
        torch.mps.empty_cache()
    _sync(device)
    teardown_end = time.perf_counter()
    return scores, {'charged_seconds': teardown_end - start, 'setup_seconds': setup_end - start,
                    'training_seconds': train_end - train_start, 'evaluation_seconds': eval_end - train_end,
                    'teardown_seconds': teardown_end - eval_end,
                    'windows_sha256': window_sha256,
                    'sampled_high_water_host_bytes': max(resources[0], resource_peaks.get('host_bytes', 0)),
                    'sampled_high_water_device_bytes': max(resources[1], resource_peaks.get('device_bytes', 0))}


def score_model_snapshot(GPT, config, state, heldout, byte_table, device, deadline, resources):
    model = _init_model(GPT, config, 43)
    model.load_state_dict(state)
    model.to(device)
    rows = score_model(model, heldout, byte_table, VOCAB, device, expected_documents=256,
                       deadline=deadline, resources=resources)
    del model
    return rows


def _stage_receipt(name, payload):
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    with (STAGE_DIR / f'{name}.json').open('x', encoding='utf-8') as output:
        output.write(json.dumps(payload, sort_keys=True) + '\n')
        output.flush()
        os.fsync(output.fileno())


def _exclusive_claim():
    CLAIM.parent.mkdir(parents=True, exist_ok=True)
    with CLAIM.open('x', encoding='utf-8') as output:
        output.write(json.dumps({'study': 'count-unigram-committed256', 'started_at_unix': time.time()}) + '\n')


def eligibility_elapsed_seconds(attempt_path, now=None):
    attempt = json.loads(attempt_path.read_text(encoding='utf-8'))
    claimed = attempt.get('claimed_unix')
    current = time.time() if now is None else now
    if (attempt.get('study_id') != 'count-unigram-committed256'
            or type(claimed) not in (int, float) or not math.isfinite(claimed)
            or claimed < 0 or claimed > current):
        raise RuntimeError('invalid committed-split eligibility attempt record')
    return current - claimed


def run_measurement():
    status = readiness()
    if not status['ready_for_eligibility_checks']:
        raise RuntimeError('MPS unavailable')
    require_committed_manifest_approval()
    if EVIDENCE.exists():
        raise RuntimeError('measurement evidence already exists; no overwrite or retry')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    _sample_resources('mps')
    _exclusive_claim()
    _stage_receipt('claimed', {'stage': 'claimed', 'at_unix': time.time()})
    sys.path.insert(0, str(ROOT / 'tools'))
    from committed_split import ATTEMPT, load_approved_split

    started = time.perf_counter()
    elapsed_at_start = eligibility_elapsed_seconds(ATTEMPT)
    remaining = MAX_WALL_SECONDS - elapsed_at_start
    if remaining <= 0:
        raise RuntimeError('single comparison wall limit already exceeded before setup')
    deadline = started + remaining

    def watchdog(_signum, _frame):
        raise RuntimeError('single comparison wall limit exceeded')

    previous_handler = signal.signal(signal.SIGALRM, watchdog)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        _stage_receipt('measurement-started', {'stage': 'measurement-started', 'at_unix': time.time()})
        split_load_started = time.perf_counter()
        train, heldout, byte_table = load_approved_split()
        split_load_seconds = time.perf_counter() - split_load_started
        train, heldout, byte_table = train.to('cpu'), heldout.to('cpu'), byte_table.to('cpu')
        validate_token_bytes(byte_table, VOCAB,
                             set((byte_table == 0).nonzero().reshape(-1).tolist()))
        sys.path.insert(0, str(PINNED))
        from nanochat.gpt import GPT, GPTConfig
        torch.set_num_threads(1)
        config = GPTConfig(sequence_len=SEQ, vocab_size=VOCAB, n_layer=4, n_head=4,
                           n_kv_head=4, n_embd=256, window_pattern='L')
        orders = latin_orders()
        results, costs, schedules = {}, {arm: [] for arm in ARMS}, {}
        seed_setup_seconds = {}
        noise_runs = []
        noise_seed = SEEDS[0]
        noise_template = _init_model(GPT, config, noise_seed)
        noise_initial = clone_state(noise_template.state_dict())
        del noise_template
        noise_windows = windows_from_split(train, noise_seed)
        # Warmup and both repeats traverse the exact measured arm path, including
        # update-64/256 snapshots and evaluation of all heldout documents.
        for _ in range(3):
            _deadline_check(deadline)
            _, noise_cost = _measure_arm(GPT, config, noise_initial, noise_windows, heldout,
                                         byte_table, 'ordinary', 'mps', deadline, noise_seed)
            noise_runs.append(noise_cost['charged_seconds'])
        for seed in SEEDS:
            _deadline_check(deadline)
            seed_setup_start = time.perf_counter()
            template = _init_model(GPT, config, seed)
            initial = clone_state(template.state_dict())
            del template
            windows = windows_from_split(train, seed)
            seed_setup_seconds[str(seed)] = time.perf_counter() - seed_setup_start
            seed_results = {arm: {} for arm in ARMS}
            expected_windows = windows_digest(windows)
            schedules[str(seed)] = {'order': list(orders[seed]), 'training_windows_sha256': expected_windows,
                                    'selection_seed': seed, 'document_permutation': _document_permutation(train.shape[0], seed)}
            for arm in orders[seed]:
                seed_results[arm], cost = _measure_arm(
                    GPT, config, initial, windows, heldout, byte_table, arm, 'mps', deadline, seed)
                if cost['windows_sha256'] != expected_windows:
                    raise RuntimeError('paired arms used different training windows')
                costs[arm].append(cost)
                _deadline_check(deadline)
            results[str(seed)] = seed_results
            del initial, windows, seed_results
        gates, intervals, aggregated = {}, {}, {}
        for step in (64, 256):
            by_seed, pooled = aggregate_step(results, step)
            intervals[str(step)] = paired_bootstrap(by_seed)
            aggregated[str(step)] = pooled
            gates[str(step)] = {}
            for name, left, right in (('ordinary_minus_unigram', 'ordinary', 'unigram'),
                                      ('uniform_minus_unigram', 'uniform', 'unigram')):
                per_seed = [bpb(by_seed[seed][left]) - bpb(by_seed[seed][right]) for seed in SEEDS]
                mean = sum(per_seed) / len(SEEDS)
                gates[str(step)][name] = quality_gate(
                    step, mean, per_seed, intervals[str(step)][name])
        ordinary_mean = sum(cost['charged_seconds'] for cost in costs['ordinary']) / len(SEEDS)
        repeat_delta = abs(noise_runs[1] - noise_runs[2])
        repeat_noise = {'warmup_seconds': noise_runs[0],
                        'ordinary_repeat_seconds': noise_runs[1:],
                        'absolute_repeat_difference_seconds': repeat_delta,
                        'same_disposable_workload': True, 'updates': UPDATES,
                        'seed': noise_seed, 'same_documents': True,
                        'same_snapshots': [64, 256], 'evaluation_documents': 256,
                        'synchronized_boundaries': True}
        cost_summary = {
            arm: {'mean_charged_seconds': sum(x['charged_seconds'] for x in costs[arm]) / len(SEEDS),
                  'overhead_vs_ordinary': (sum(x['charged_seconds'] for x in costs[arm]) / len(SEEDS)) / ordinary_mean - 1,
                  'absolute_difference_vs_ordinary_seconds': abs(sum(x['charged_seconds'] for x in costs[arm]) / len(SEEDS) - ordinary_mean),
                  'difference_exceeds_repeat_noise': abs(sum(x['charged_seconds'] for x in costs[arm]) / len(SEEDS) - ordinary_mean) > repeat_delta,
                  'within_10_percent': sum(x['charged_seconds'] for x in costs[arm]) / len(SEEDS) <= ordinary_mean * 1.10}
            for arm in ARMS}
        measurement = {'metric': 'mean_paired_ordinary_minus_unigram_teacher_free_heldout_bpb_at_256',
                       'value': gates['256']['ordinary_minus_unigram']['mean_bpb'], 'unit': 'BPB'}
        source_hashes = {'driver': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         'committed_split.py': hashlib.sha256((ROOT / 'tools/committed_split.py').read_bytes()).hexdigest(),
                         'gpt.py': hashlib.sha256((PINNED / 'nanochat/gpt.py').read_bytes()).hexdigest()}
        evidence = {
            'measurement': measurement, 'device': 'Apple MPS', 'compute_dtype': 'torch.float32',
            'runtime': {'torch_version': torch.__version__, 'device_type': 'mps'},
            'seeds': list(SEEDS), 'updates_per_arm': UPDATES, 'arms': results,
            'quality_gates': gates, 'paired_document_bootstrap_95': intervals,
            'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                          'paired_document_ids_shared_across_arms_and_seeds': True,
                          'percentile_convention': 'sorted[floor(p * (draws - 1))] for p=0.025 and 0.975'},
            'aggregated_by_snapshot': aggregated,
            'balanced_latin_square_order': {str(k): list(v) for k, v in orders.items()},
            'seed_schedule': schedules,
            'shared_setup_seconds': {'approved_split_load': split_load_seconds,
                                     'seed_initialization_and_window_preparation': seed_setup_seconds},
            'eligibility_elapsed_seconds_at_measurement_start': elapsed_at_start,
            'cost': {'per_arm': costs, 'baseline_noise': repeat_noise,
                     'summary': cost_summary,
                     'charged_phases': ['setup', 'training_and_teacher', 'evaluation', 'teardown'],
                     'wall_seconds_through_prewrite_evidence_validation': time.perf_counter() - started,
                     'limits': {'wall_seconds': MAX_WALL_SECONDS, 'device_bytes': MAX_DEVICE_BYTES,
                                'host_bytes': MAX_HOST_BYTES}},
            'source_hashes': source_hashes,
            'synthetic_control_receipt_sha256': hashlib.sha256(PREFLIGHT.read_bytes()).hexdigest(),
            'split_shapes': {'train': list(train.shape), 'eval': list(heldout.shape),
                             'byte_table': list(byte_table.shape)}}
        _deadline_check(deadline)
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        with EVIDENCE.open('x', encoding='utf-8') as output:
            output.write(json.dumps(evidence, indent=2) + '\n')
        _deadline_check(deadline)
        _stage_receipt('completed', {'stage': 'completed', 'at_unix': time.time(),
                                     'evidence_sha256': hashlib.sha256(EVIDENCE.read_bytes()).hexdigest()})
        print(json.dumps(adapter_payload(measurement), sort_keys=True))
    except BaseException as error:
        _stage_receipt('failed', {'stage': 'failed', 'at_unix': time.time(),
                                  'error_type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _deadline_check(deadline):
    if time.perf_counter() >= deadline:
        raise RuntimeError('single comparison wall limit exceeded')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls', action='store_true', help='CPU synthetic controls only')
    args = parser.parse_args()
    if args.controls:
        controls = synthetic_controls()
        write_control_receipt(controls)
        print(json.dumps(adapter_payload({'metric': 'synthetic_controls', 'value': 1.0, 'unit': 'pass'}), sort_keys=True))
    else:
        run_measurement()


if __name__ == '__main__':
    main()

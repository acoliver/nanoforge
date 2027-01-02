"""Pinned ordered256 training and paired evidence aggregation.

The caller owns eligibility, durable claims, census, evidence persistence and
Forge output. This module accepts only already-approved in-memory token rows.
"""
from __future__ import annotations

import resource
import sys
import random
import time
import torch
import torch.nn.functional as F
from model_bpb import model_only_bpb, validate_token_bytes

SEEDS = (79101, 79102, 79103)
ARMS = ('ordinary', 'unigram', 'uniform')
VOCAB, UPDATES, BATCH, WEIGHT = 32768, 256, 2, 0.5
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 2000, 791031
HOST_LIMIT_BYTES, DEVICE_LIMIT_BYTES = 64 * 1024**3, 16 * 1024**3


def _sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('ordered256 training deadline exceeded')


def _clone(state):
    return {key: value.detach().clone() for key, value in state.items()}


def _memory(device, high_water):
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        host *= 1024
    accelerator = torch.mps.current_allocated_memory() if device == 'mps' else 0
    high_water['host_bytes'] = max(high_water['host_bytes'], host)
    high_water['device_bytes'] = max(high_water['device_bytes'], accelerator)
    if host > HOST_LIMIT_BYTES or accelerator > DEVICE_LIMIT_BYTES:
        raise MemoryError('ordered256 memory budget exceeded')


def _configure_device_limit(device):
    if device == 'mps':
        recommended = torch.mps.recommended_max_memory()
        fraction = min(1.0, DEVICE_LIMIT_BYTES / recommended)
        torch.mps.set_per_process_memory_fraction(fraction)


def _teacher(counts, vocab):
    if (not isinstance(counts, torch.Tensor) or counts.device.type != 'cpu'
            or counts.dtype != torch.int64 or counts.shape != (vocab,)
            or type(vocab) is not int or vocab < 1 or (counts < 0).any()):
        raise ValueError('invalid unigram count state')
    total = counts.sum(dtype=torch.int64)
    q = counts.to(torch.float64).add_(0.5 / vocab).div_(total.to(torch.float64) + 0.5)
    return q.to(torch.float32)


def _target(arm, counts, labels, vocab):
    if arm not in ARMS or ((labels < 0) | (labels >= vocab)).any():
        raise ValueError('invalid arm or labels')
    if arm == 'ordinary':
        return None
    if arm == 'unigram':
        if counts is None:
            raise ValueError('unigram arm requires past counts')
        q = _teacher(counts, vocab).to(labels.device).expand(*labels.shape, vocab)
    else:
        q = torch.full((*labels.shape, vocab), 1 / vocab, dtype=torch.float32,
                       device=labels.device)
    targets = (1 - WEIGHT) * F.one_hot(labels, vocab).float() + WEIGHT * q
    if not torch.isfinite(targets).all() or (targets < 0).any() or not torch.allclose(
            targets.sum(-1), torch.ones_like(targets.sum(-1)), atol=1e-6, rtol=0):
        raise RuntimeError('invalid target distribution')
    return targets


def _train_arm(model, optimizer, windows, arm, vocab, device, deadline,
               snapshot_steps=(64, 256), high_water=None):
    counts = torch.zeros(vocab, dtype=torch.int64) if arm == 'unigram' else None
    snapshots = {}
    high_water = high_water if high_water is not None else {'host_bytes': 0, 'device_bytes': 0}
    model.train()
    for completed, (inputs, labels) in enumerate(windows, start=1):
        _check_deadline(deadline)
        _memory(device, high_water)
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        if logits.dtype != torch.float32:
            raise RuntimeError('training logits must be FP32')
        targets = _target(arm, counts, labels, vocab)
        loss = (F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1)) if targets is None
                else -(targets * F.log_softmax(logits, dim=-1)).sum(-1).mean())
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        _memory(device, high_water)
        if counts is not None:
            counts.add_(torch.bincount(labels.reshape(-1).to('cpu'), minlength=vocab))
        if completed in snapshot_steps:
            snapshots[completed] = _clone(model.state_dict())
    if len(windows) != max(snapshot_steps) or set(snapshots) != set(snapshot_steps):
        raise RuntimeError('training update or snapshot count mismatch')
    return snapshots


def _windows(rows, seed, updates=UPDATES, batch=BATCH):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return [(torch.stack([rows[order[(step * batch + j) % len(order)]]
                         for j in range(batch)])[:, :-1],
             torch.stack([rows[order[(step * batch + j) % len(order)]]
                          for j in range(batch)])[:, 1:]) for step in range(updates)]


def _score(model, eval_rows, token_bytes, vocab, device, deadline, high_water=None):
    model.eval()
    high_water = high_water if high_water is not None else {'host_bytes': 0, 'device_bytes': 0}
    result = []
    with torch.no_grad():
        for document_id, document in enumerate(eval_rows):
            _check_deadline(deadline)
            _memory(device, high_water)
            tokens = document.to(device)
            logits = model(tokens[:-1].unsqueeze(0))
            labels = tokens[1:].unsqueeze(0)
            losses = F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1),
                                     reduction='none')
            _, bits, byte_count = model_only_bpb(losses.cpu().double(), document[1:], token_bytes)
            result.append({'document_id': document_id, 'bits': bits, 'bytes': byte_count})
    return result


def _bpb(rows, indices=None):
    selected = rows if indices is None else [rows[index] for index in indices]
    byte_count = sum(row['bytes'] for row in selected)
    if byte_count <= 0:
        raise ValueError('empty BPB denominator')
    return sum(row['bits'] for row in selected) / byte_count


def _paired(by_seed):
    if set(by_seed) != set(SEEDS):
        raise ValueError('exactly the three frozen paired seeds are required')
    reference = None
    for seed in SEEDS:
        arms = by_seed[seed]
        if set(arms) != set(ARMS) or not arms['ordinary']:
            raise ValueError('all arms require nonempty evidence')
        ids = [(row['document_id'], row['bytes']) for row in arms['ordinary']]
        if any([(row['document_id'], row['bytes']) for row in arms[arm]] != ids
               for arm in ARMS[1:]):
            raise ValueError('arms have mismatched document IDs or byte denominators')
        if reference is None:
            reference = ids
        elif reference != ids:
            raise ValueError('seeds have mismatched document identities')
    return reference


def _bootstrap(by_seed):
    import math
    documents = len(_paired(by_seed))
    rng = random.Random(BOOTSTRAP_SEED)
    samples = {'ordinary_minus_unigram': [], 'uniform_minus_unigram': []}
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = [rng.randrange(documents) for _ in range(documents)]
        for name, left in (('ordinary_minus_unigram', 'ordinary'),
                           ('uniform_minus_unigram', 'uniform')):
            contrasts = [_bpb(by_seed[seed][left], chosen) -
                         _bpb(by_seed[seed]['unigram'], chosen) for seed in SEEDS]
            samples[name].append(sum(contrasts) / len(contrasts))
    return {name: [sorted(values)[math.floor(.025 * (len(values) - 1))],
                   sorted(values)[math.floor(.975 * (len(values) - 1))]]
            for name, values in samples.items()}


def _quality(by_seed, intervals):
    gates = {}
    for name, left in (('ordinary_minus_unigram', 'ordinary'),
                       ('uniform_minus_unigram', 'uniform')):
        per_seed = [_bpb(by_seed[seed][left]) - _bpb(by_seed[seed]['unigram'])
                    for seed in SEEDS]
        mean = sum(per_seed) / len(SEEDS)
        gates[name] = {'mean_bpb': mean, 'per_seed_bpb': per_seed,
                       'bootstrap_95': intervals[name],
                       'pass': mean >= .005 and intervals[name][0] > 0
                               and all(value > 0 for value in per_seed)}
    return gates


def _latin_orders():
    return {seed: tuple(ARMS[(index + offset) % 3] for index in range(3))
            for offset, seed in enumerate(SEEDS)}


def _run_arm(model_factory, initial, windows, eval_rows, token_bytes, arm, device,
             deadline, snapshot_steps=(64, 256)):
    _check_deadline(deadline)
    _sync(device)
    started = time.monotonic()
    model = model_factory()
    high_water = {'host_bytes': 0, 'device_bytes': 0}
    _memory(device, high_water)
    model.load_state_dict(initial)
    if any(not torch.equal(value, initial[name]) for name, value in model.state_dict().items()):
        raise RuntimeError('paired initialization mismatch')
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    _sync(device)
    setup_end = time.monotonic()
    _memory(device, high_water)
    snapshots = _train_arm(model, optimizer, windows, arm, token_bytes.numel(), device,
                           deadline, snapshot_steps, high_water)
    _sync(device)
    train_end = time.monotonic()
    scores = {}
    for step, state in snapshots.items():
        scorer = model_factory()
        _memory(device, high_water)
        scorer.load_state_dict(state)
        scorer.to(device)
        scores[step] = _score(scorer, eval_rows, token_bytes, token_bytes.numel(), device, deadline, high_water)
        del scorer
    _sync(device)
    eval_end = time.monotonic()
    del state, snapshots, optimizer, model
    if device == 'mps':
        torch.mps.empty_cache()
    _sync(device)
    _memory(device, high_water)
    ended = time.monotonic()
    return scores, {'charged_seconds': ended - started,
                    'setup_seconds': setup_end - started,
                    'training_seconds': train_end - setup_end,
                    'evaluation_seconds': eval_end - train_end,
                    'teardown_seconds': ended - eval_end,
                    'memory_high_water': high_water}


def _execute(train_rows, eval_rows, token_bytes, deadline, device, model_factory,
             seeds, updates, warmup):
    orders = {seed: tuple(ARMS[(index + offset) % 3] for index in range(3))
              for offset, seed in enumerate(seeds)}
    steps = (64, 256) if updates == 256 else (updates,)
    startup_memory = {'host_bytes': 0, 'device_bytes': 0}
    _memory(device, startup_memory)
    warm_cost = None
    if warmup:
        warm_windows = _windows(train_rows, seeds[0], updates)
        warm_initial = _clone(model_factory().state_dict())
        _, warm_cost = _run_arm(model_factory, warm_initial, warm_windows, eval_rows,
                                token_bytes, 'ordinary', device, deadline, steps)
    results = {seed: {arm: {} for arm in ARMS} for seed in seeds}
    costs = {arm: [] for arm in ARMS}
    schedules = {}
    initial_equal = True
    windows_equal = True
    for seed in seeds:
        _check_deadline(deadline)
        torch.manual_seed(seed)
        template = model_factory()
        initial = _clone(template.state_dict())
        del template
        windows = _windows(train_rows, seed, updates)
        state_reference = _clone(initial)
        window_reference = [(inputs.clone(), labels.clone()) for inputs, labels in windows]
        schedules[str(seed)] = {'order': list(orders[seed]), 'selection_seed': seed}
        for arm in orders[seed]:
            torch.manual_seed(seed)
            scored, cost = _run_arm(model_factory, initial, windows, eval_rows, token_bytes,
                                    arm, device, deadline, steps)
            results[seed][arm] = scored
            initial_equal = initial_equal and all(torch.equal(initial[key], state_reference[key])
                                                  for key in initial)
            windows_equal = windows_equal and all(
                torch.equal(actual, reference)
                for pair, baseline in zip(windows, window_reference)
                for actual, reference in zip(pair, baseline))
            if not initial_equal or not windows_equal:
                raise RuntimeError('paired inputs changed')
            costs[arm].append({'seed': seed, **cost})
        del initial, windows, state_reference, window_reference
    evidence = {}
    for step in steps:
        by_seed = {seed: {arm: results[seed][arm][step] for arm in ARMS} for seed in seeds}
        if step == 256:
            intervals = _bootstrap(by_seed)
            gates = _quality(by_seed, intervals)
            evidence[str(step)] = {'contrasts': gates, 'bootstrap_draws': BOOTSTRAP_DRAWS,
                                   'bootstrap_seed': BOOTSTRAP_SEED}
        else:
            evidence[str(step)] = {'contrasts': {
                name: {'mean_bpb': sum(_bpb(by_seed[seed][left]) - _bpb(by_seed[seed]['unigram'])
                                      for seed in seeds) / len(seeds), 'descriptive_only': True}
                for name, left in (('ordinary_minus_unigram', 'ordinary'),
                                   ('uniform_minus_unigram', 'uniform'))}}
    ordinary = sum(item['charged_seconds'] for item in costs['ordinary']) / len(seeds)
    arm_means = {arm: sum(item['charged_seconds'] for item in costs[arm]) / len(seeds)
                 for arm in ARMS}
    repeat_values = [item['charged_seconds'] for item in costs['ordinary']]
    overhead = {arm: arm_means[arm] / ordinary - 1 for arm in ARMS}
    cost_pass = arm_means['unigram'] <= arm_means['ordinary'] * 1.10
    return {'results': results, 'evidence': evidence, 'schedules': schedules,
            'costs': costs, 'shared_inputs': {'initial_state_equal': initial_equal,
            'training_windows_equal': windows_equal}, 'memory_high_water': startup_memory,
            'cost_summary': {'mean_seconds': arm_means,
            'overhead_vs_ordinary': overhead, 'within_10_percent': cost_pass,
            'unigram_within_10_percent': cost_pass,
            'uniform_within_10_percent': arm_means['uniform'] <= arm_means['ordinary'] * 1.10,
            'ordinary_seed_range_seconds': [min(repeat_values), max(repeat_values)],
            'warmup_seconds': None if warm_cost is None else warm_cost['charged_seconds']}}


def train(train_rows, eval_rows, token_bytes, deadline: float) -> dict:
    """Train and score frozen paired arms; inputs are preselected token tensors."""
    if not torch.backends.mps.is_available():
        raise RuntimeError('ordered256 production training requires Apple MPS')
    train_rows = torch.as_tensor(train_rows, dtype=torch.long, device='cpu')
    eval_rows = torch.as_tensor(eval_rows, dtype=torch.long, device='cpu')
    from nanochat.common import COMPUTE_DTYPE
    if COMPUTE_DTYPE != torch.float32:
        raise RuntimeError('pinned nanochat compute dtype must be FP32')
    token_bytes = validate_token_bytes(token_bytes, VOCAB,
                                       set((torch.as_tensor(token_bytes) == 0).nonzero().reshape(-1).tolist()))
    if train_rows.ndim != 2 or train_rows.shape != (512, 65):
        raise ValueError('training rows must be exactly [512, 65] token IDs')
    if eval_rows.ndim != 2 or eval_rows.shape[1] != 65 or len(eval_rows) != 256:
        raise ValueError('evaluation rows must be exactly [256, 65] token IDs')
    for rows in (train_rows, eval_rows):
        if ((rows < 0) | (rows >= VOCAB)).any():
            raise ValueError('token ID outside pinned vocabulary')
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(sequence_len=64, vocab_size=VOCAB, n_layer=4, n_head=4,
                       n_kv_head=4, n_embd=256, window_pattern='L')
    def factory():
        model = GPT(config).to('cpu')
        model.init_weights()
        return model
    torch.set_num_threads(1)
    _configure_device_limit('mps')
    setup_memory = {'host_bytes': 0, 'device_bytes': 0}
    _memory('mps', setup_memory)
    _check_deadline(deadline)
    # Ordinary warmup and two separately charged ordinary repeats.
    # Match the workload dimensions without exposing a reserved example or seed.
    torch.manual_seed(90256)
    disposable = torch.randint(VOCAB, (768, 65), device='cpu')
    warm_windows = _windows(disposable[:512], 90256)
    warm_eval = disposable[512:]
    warm_bytes = torch.ones(VOCAB, dtype=torch.long)
    template = factory()
    initial = _clone(template.state_dict())
    del template
    _memory('mps', setup_memory)
    _, warm_cost = _run_arm(factory, initial, warm_windows, warm_eval, warm_bytes,
                            'ordinary', 'mps', deadline)
    warm = {'charged_seconds': warm_cost['charged_seconds']}
    repeats = []
    for _ in range(2):
        _, repeat_cost = _run_arm(factory, initial, warm_windows, warm_eval, warm_bytes,
                                  'ordinary', 'mps', deadline)
        repeats.append(repeat_cost)
    del initial, warm_windows, warm_eval, warm_bytes, disposable
    measured = _execute(train_rows, eval_rows, token_bytes, deadline, 'mps', factory,
                        SEEDS, UPDATES, False)
    ordinary_repeat_seconds = [item['charged_seconds'] for item in repeats]
    repeat_noise = abs(ordinary_repeat_seconds[1] - ordinary_repeat_seconds[0])
    quality = measured['evidence']['256']['contrasts']
    value = quality['ordinary_minus_unigram']['mean_bpb']
    return {'value': float(value), 'quality_pass': bool(all(item['pass'] for item in quality.values())),
            'cost_pass': bool(measured['cost_summary']['within_10_percent']),
            'details': {'timing_control': 'generated CPU token IDs, disposable initialization; full ordinary workload on MPS',
                        'evidence': measured['evidence'], 'cost_summary': measured['cost_summary'],
                        'seed_labelled_costs': measured['costs'],
                        'ordinary_repeat_seconds': ordinary_repeat_seconds,
                        'ordinary_repeat_difference_seconds': repeat_noise,
                        'warmup_seconds': warm['charged_seconds'],
                        'warmup_cost': warm_cost, 'repeat_costs': repeats,
                        'shared_setup_memory': setup_memory,
                        'paired_document_results': {
                            str(seed): {arm: {str(step): rows for step, rows in measured['results'][seed][arm].items()}
                                        for arm in ARMS} for seed in SEEDS},
                        'schedules': measured['schedules']}}


def synthetic_controls():
    """Exercise disposable CPU behavior only; no data or model weights are read."""
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(11, 8)
            self.head = torch.nn.Linear(8, 11)
        def forward(self, tokens):
            return self.head(self.embedding(tokens))

    torch.manual_seed(90256)
    model = Tiny()
    initial = _clone(model.state_dict())
    docs = torch.randint(0, 11, (6, 5))
    windows = _windows(docs, 90256, updates=4, batch=2)
    checks = {}

    # Compare the production tensor teacher with a separate scalar oracle.
    past_token_ids = [1, 1, 2, 4, 4, 4, 7]
    known_counts = [past_token_ids.count(token) for token in range(11)]
    count_tensor = torch.tensor(known_counts, dtype=torch.int64)
    actual_q = _teacher(count_tensor, 11)
    denominator = sum(known_counts) + .5
    expected_q = torch.tensor([(count + .5 / 11) / denominator
                               for count in known_counts], dtype=torch.float32)
    checks['tensor_teacher_matches_numeric_oracle'] = torch.allclose(
        actual_q, expected_q, atol=1e-7, rtol=0)

    labels = torch.tensor([[0, 1, 7]])
    for arm, teacher in [('unigram', expected_q), ('uniform', torch.full((11,), 1 / 11))]:
        mixture = torch.stack([teacher / 2 + torch.eye(11)[i] / 2 for i in (0, 1, 7)])
        checks[arm + '_half_mixture'] = torch.allclose(
            _target(arm, count_tensor, labels, 11)[0], mixture, atol=1e-7, rtol=0)

    trace_windows_a = [(torch.tensor([[0, 1]]), torch.tensor([[1, 1]])),
                       (torch.tensor([[1, 2]]), torch.tensor([[2, 2]])),
                       (torch.tensor([[2, 3]]), torch.tensor([[3, 3]]))]
    trace_windows_b = [(inputs.clone(), labels.clone()) for inputs, labels in trace_windows_a]
    trace_windows_b[1] = (trace_windows_b[1][0], torch.tensor([[7, 7]]))

    class CountingOptimizer:
        def __init__(self, optimizer):
            self.optimizer = optimizer
            self.steps = 0
        def zero_grad(self, **kwargs):
            self.optimizer.zero_grad(**kwargs)
        def step(self):
            self.optimizer.step()
            self.steps += 1

    def trace_arm(windows_for_arm):
        target_calls = []
        optimizer = None
        original_target = _target
        def recording_target(arm, counts, labels, vocab):
            result = original_target(arm, counts, labels, vocab)
            teacher = _teacher(counts, vocab) if arm == 'unigram' else None
            target_calls.append((counts.clone(), result.clone(),
                                 None if teacher is None else teacher.clone(),
                                 optimizer.steps))
            return result
        globals()['_target'] = recording_target
        try:
            traced_model = Tiny()
            traced_model.load_state_dict(initial)
            optimizer = CountingOptimizer(torch.optim.SGD(traced_model.parameters(), lr=.001))
            _train_arm(traced_model, optimizer, windows_for_arm, 'unigram', 11, 'cpu',
                       time.monotonic() + 30, (3,))
            return target_calls, optimizer.steps
        finally:
            globals()['_target'] = original_target

    trace_a, updates_a = trace_arm(trace_windows_a)
    trace_b, updates_b = trace_arm(trace_windows_b)
    def expected_counts(windows_for_arm):
        running = torch.zeros(11, dtype=torch.int64)
        result = []
        for _, labels in windows_for_arm:
            result.append(running.clone())
            running += torch.bincount(labels.reshape(-1), minlength=11)
        return result
    prefix_a, prefix_b = expected_counts(trace_windows_a), expected_counts(trace_windows_b)
    checks['train_arm_exact_update_count'] = (
        updates_a == updates_b == len(trace_windows_a) and
        [call[3] for call in trace_a] == [0, 1, 2] and
        [call[3] for call in trace_b] == [0, 1, 2])
    checks['train_arm_prefix_counts_only'] = (
        all(torch.equal(trace_a[index][0], prefix_a[index]) for index in range(3)) and
        all(torch.equal(trace_b[index][0], prefix_b[index]) for index in range(3)))
    checks['future_label_perturbation_causal'] = (
        torch.equal(trace_a[0][2], trace_b[0][2]) and
        torch.equal(trace_a[1][2], trace_b[1][2]) and
        not torch.equal(trace_a[2][2], trace_b[2][2]))
    checks['new_arm_resets_counts'] = torch.equal(
        trace_b[0][0], torch.zeros(11, dtype=torch.int64))

    original_teacher = _teacher
    try:
        globals()['_teacher'] = lambda counts, vocab: torch.full(
            (vocab,), 1 / vocab, dtype=torch.float32)
        uniform_trace, _ = trace_arm(trace_windows_b)
    finally:
        globals()['_teacher'] = original_teacher
    checks['permanently_uniform_teacher_rejected'] = (
        torch.equal(uniform_trace[1][2], uniform_trace[2][2]) and
        not torch.equal(trace_a[1][2], trace_a[2][2]))

    # Ordinary must match native CE in gradients, update, and optimizer state.
    ordinary_a, ordinary_b = Tiny(), Tiny()
    ordinary_a.load_state_dict(initial); ordinary_b.load_state_dict(initial)
    opt_a = torch.optim.AdamW(ordinary_a.parameters(), lr=2e-4)
    opt_b = torch.optim.AdamW(ordinary_b.parameters(), lr=2e-4)
    x, y = windows[0]
    loss_a = F.cross_entropy(ordinary_a(x).reshape(-1, 11), y.reshape(-1))
    loss_a.backward()
    opt_a.step()
    _train_arm(ordinary_b, opt_b, windows[:1], 'ordinary', 11, 'cpu', time.monotonic() + 30, (1,))
    same_parameters = all(torch.equal(a, b) for a, b in zip(ordinary_a.parameters(), ordinary_b.parameters()))
    same_optimizer = all(torch.equal(opt_a.state[a][key], opt_b.state[b][key])
                         for a, b in zip(ordinary_a.parameters(), ordinary_b.parameters())
                         for key in opt_a.state[a])
    checks['ordinary_native_ce_parameter_and_optimizer_parity'] = same_parameters and same_optimizer

    soft = _target('unigram', torch.tensor([0, 0, 3, 0, 0, 1, 0, 0, 0, 0, 0]),
                   torch.tensor([[2, 4]]), 11)
    checks['soft_target_mass_and_support'] = bool(
        torch.allclose(soft.sum(-1), torch.ones_like(soft.sum(-1)), atol=1e-6, rtol=0)
        and (soft >= 0).all() and (soft > 0).all())
    checks['ordinary_bypasses_soft_target'] = _target('ordinary', None, y, 11) is None
    invalid_states = [torch.tensor([-1] + [0] * 10, dtype=torch.int64),
                      torch.tensor([0] * 11, dtype=torch.float32),
                      torch.zeros(10, dtype=torch.int64)]
    for invalid in invalid_states:
        try:
            _teacher(invalid, 11)
        except ValueError:
            continue
        raise AssertionError('invalid unigram count distribution accepted')
    checks['invalid_distribution_rejected'] = True

    snapshots = _train_arm(model, torch.optim.SGD(model.parameters(), lr=.001), windows,
                           'unigram', 11, 'cpu', time.monotonic() + 30, (2, 4))
    checks['both_snapshots'] = set(snapshots) == {2, 4}
    evidence = {seed: {arm: [{'document_id': i, 'bits': 10.0 + offset + i / 10,
                             'bytes': 4 + i} for i in range(4)]
                       for arm, offset in zip(ARMS, (.2, .1, .15))} for seed in SEEDS}
    intervals = _bootstrap(evidence)
    gates = _quality(evidence, intervals)
    # This fixture has a constant paired bits difference per document, so
    # bootstrap endpoints depend only on the resampled byte totals.
    rng = random.Random(791031)
    totals = sorted(sum(rng.randrange(4) + 4 for _ in range(4)) for _ in range(2000))
    checks['paired_bootstrap_and_both_gates'] = (
        len(intervals) == 2 and BOOTSTRAP_DRAWS == 2000 and all(
            abs(gates[name]['mean_bpb'] - delta / 22) < 1e-12 and gates[name]['pass'] and
            abs(intervals[name][0] - delta / totals[1950]) < 1e-12 and
            abs(intervals[name][1] - delta / totals[50]) < 1e-12
            for name, delta in [('ordinary_minus_unigram', .4), ('uniform_minus_unigram', .2)]))
    for left in ('ordinary', 'uniform'):
        name = left + '_minus_unigram'
        other = 'uniform_minus_unigram' if left == 'ordinary' else 'ordinary_minus_unigram'
        nonpositive = _quality(evidence, {**intervals, name: [0., .02]})
        checks[left + '_requires_positive_interval'] = not nonpositive[name]['pass'] and nonpositive[other]['pass']
        for case, affected, offset in [('seed', SEEDS[:1], 0.), ('mean', SEEDS, .01)]:
            altered = {seed: dict(arms) for seed, arms in evidence.items()}
            for seed in affected:
                altered[seed][left] = [dict(row, bits=row['bits'] + offset)
                                       for row in evidence[seed]['unigram']]
            screened = _quality(altered, intervals)
            checks[left + '_requires_' + case] = not screened[name]['pass'] and screened[other]['pass']
    broken = {seed: {arm: [dict(row) for row in evidence[seed][arm]] for arm in ARMS}
              for seed in SEEDS}
    broken[SEEDS[0]]['uniform'][0]['bytes'] += 1
    try:
        _paired(broken)
    except ValueError:
        checks['mismatched_documents_rejected'] = True
    else:
        raise AssertionError('mismatched document denominators accepted')
    checks['latin_square_balanced'] = len({order[0] for order in _latin_orders().values()}) == 3
    actual = [tuple(row.tolist()) for inputs, labels in windows[:3]
              for row in torch.cat((inputs, labels[:, -1:]), dim=1)]
    checks['document_isolation'] = sorted(actual) == sorted(tuple(row.tolist()) for row in docs)
    checks['chronology'] = all(torch.equal(x[:, 1:], y[:, :-1]) for x, y in windows)
    checks['cpu_only'] = all(t.device.type == 'cpu' for t in docs) and next(model.parameters()).device.type == 'cpu'
    return checks

"""Two invocations share a permanent eligibility claim, a private split and one clock."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import eligibility_runner
from count_unigram_ordered256 import STUDY_ID, TOTAL_SECONDS, _persist_manifest, _validate_approval

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / 'runs/holdout'
PRIVATE = HOLDOUT / STUDY_ID
CLAIM = HOLDOUT / (STUDY_ID + '.attempt.json')
MANIFEST = PRIVATE / 'ordered-identities.json'
TRAIN_CLAIM = PRIVATE / 'training.attempt.json'
STUDY = ROOT / 'studies' / STUDY_ID
APPROVAL = STUDY / 'approval.json'
EVIDENCE = STUDY / 'evidence.json'


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def head():
    return git('rev-parse', 'HEAD').decode().strip()


def _ready():
    import torch
    from nanochat import gpt
    from nanochat.common import COMPUTE_DTYPE
    pin = ROOT.parent / 'nanochat-pinned'
    if (Path(gpt.__file__).resolve() != pin / 'nanochat/gpt.py'
            or git('-C', str(pin), 'rev-parse', 'HEAD').decode().strip() != '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd'
            or git('-C', str(pin), 'status', '--porcelain')):
        raise RuntimeError('expected clean pinned nanochat checkout')
    if not torch.backends.mps.is_available() or COMPUTE_DTYPE != torch.float32:
        raise RuntimeError('FP32 and Apple MPS are required')
    if Path(os.environ['NANOFORGE_HOLDOUT_DIR']).resolve() != HOLDOUT or PRIVATE.resolve() != PRIVATE:
        raise RuntimeError('expected checkout-local private storage')
    if (git('diff', 'HEAD', '--name-only', '--', 'tools', 'forge.py') or
            git('branch', '--show-current').strip() != b'main'):
        raise RuntimeError('study code must be committed on main')
    forecast = json.loads(git('show', f'HEAD:predictions/{STUDY_ID}/forecast.json'))
    lean = ROOT / forecast['lean'].split('#')[0]
    if hashlib.sha256(lean.read_bytes()).hexdigest() != forecast['lean_sha256']:
        raise RuntimeError('Lean source changed')
    if (ROOT / 'outcomes' / (STUDY_ID + '.json')).exists() or EVIDENCE.exists():
        raise RuntimeError('closed study or existing evidence')
    torch.set_num_threads(1)
    from ordered256_training import synthetic_controls
    checks = synthetic_controls()
    if not checks or not all(value is True for value in checks.values()):
        raise RuntimeError('synthetic training checks failed')
    subprocess.run(['lake', 'env', 'lean', str(lean)], cwd=ROOT, check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sys.path.insert(0, str(ROOT))
    from forge import measurement_status
    trial = _adapter(0.003)
    if (measurement_status(json.dumps(trial)) != 'complete' or
            measurement_status(json.dumps({**trial, 'extra': True})) != 'invalid-measurement'):
        raise RuntimeError('Forge parser control failed')
    return {**checks, 'proof_checked': True, 'parser_checked': True}


def _adapter(value):
    return {'status': 'ok', 'controls_valid': True, 'measurement': {
        'metric': 'ordinary_minus_unigram_teacher_free_bpb_at_256', 'unit': 'BPB', 'value': value}}


def _budget(claim):
    elapsed = time.time() - float(claim.get('setup_unix', claim['claimed_unix']))
    if not 0 <= elapsed < TOTAL_SECONDS:
        raise TimeoutError('invalid or exhausted shared eligibility clock')
    return TOTAL_SECONDS - elapsed


def _expired(*_):
    raise TimeoutError('shared eligibility clock expired')


def _load(revision, deadline):
    from ordered256_inventory import verify_inventory
    from ordered256_census import census
    from ordered256_training import _memory
    data = Path(os.environ['NANOFORGE_DATA_ROOT'])
    provenance = verify_inventory(ROOT, data, revision)
    split, train_rows, eval_rows, token_bytes = census(data, HOLDOUT, deadline)
    _memory('cpu', {'host_bytes': 0, 'device_bytes': 0})
    return {'provenance': provenance, 'split': split,
            'attempt_sha256': hashlib.sha256(CLAIM.read_bytes()).hexdigest()}, (train_rows, eval_rows, token_bytes)


def _discover(revision):
    claim = json.loads(CLAIM.read_bytes())
    remaining = _budget(claim)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    manifest, _ = _load(revision, time.monotonic() + remaining)
    digest = _persist_manifest(MANIFEST, encode(manifest))
    if head() != revision:
        raise RuntimeError('HEAD changed during eligibility')
    return {'status': 'awaiting-independent-review', 'manifest_sha256': digest,
            'remaining_seconds': _budget(claim)}


def _approved(revision):
    claim = json.loads(CLAIM.read_bytes())
    if claim['study_id'] != STUDY_ID or claim['state'] != 'eligibility-started':
        raise RuntimeError('eligibility claim mismatch')
    remaining = _budget(claim)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    deadline = time.monotonic() + remaining
    original = claim['revision']
    rel = str(APPROVAL.relative_to(ROOT))
    if (git('rev-list', '--parents', '-n', '1', revision).decode().split() != [revision, original]
            or git('diff', '--name-only', original, revision).decode().splitlines() != [rel]):
        raise RuntimeError('expected only the approval commit after eligibility')
    raw = git('show', revision + ':' + rel)
    if APPROVAL.is_symlink() or APPROVAL.read_bytes() != raw or MANIFEST.is_symlink():
        raise RuntimeError('approval or private split replaced')
    saved = MANIFEST.read_bytes()
    digest = hashlib.sha256(saved).hexdigest()
    _validate_approval(raw, STUDY_ID, digest)
    checked, tensors = _load(original, deadline)
    if encode(checked) != saved or MANIFEST.read_bytes() != saved or head() != revision:
        raise RuntimeError('second census, revision or provenance mismatch')
    _budget(claim)
    from ordered256_training import train
    result = train(*tensors, deadline)
    adapter = _adapter(result['value'])
    if not math.isfinite(result['value']) or head() != revision:
        raise RuntimeError('invalid measurement or changed HEAD')
    evidence = {'study_id': STUDY_ID, 'revision': revision, 'eligibility_revision': original,
                'manifest_sha256': digest, 'measurement': adapter['measurement'],
                'seconds_through_aggregation': TOTAL_SECONDS - _budget(claim), **result}
    _persist_manifest(EVIDENCE, encode(evidence))
    _persist_manifest(PRIVATE / 'complete.json', encode({'remaining_seconds': _budget(claim)}))
    _budget(claim)
    return adapter


def execute(eligibility):
    started = time.time()
    _ready()
    revision = head()
    if not eligibility:
        marker = ROOT / 'runs/loop' / (STUDY_ID + '.running')
        if json.loads(marker.read_bytes()) != {'study': STUDY_ID, 'head': revision, 'status': 'running'}:
            raise RuntimeError('expected bounded Forge launch')
    handler = signal.signal(signal.SIGALRM, _expired)
    try:
        return eligibility_runner.run_once(
            CLAIM if eligibility else TRAIN_CLAIM, ('NANOFORGE_DATA_ROOT',),
            lambda: revision, _discover if eligibility else _approved,
            {'study_id': STUDY_ID, 'revision': revision,
             'setup_unix': str(started), 'phase': 'eligibility' if eligibility else 'measurement'})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)


def cli(argv):
    if argv not in ([], ['--eligibility'], ['--check']):
        raise SystemExit('usage: count_unigram_ordered256.py [--check | --eligibility]')
    if argv == ['--check']:
        print(json.dumps(_ready(), sort_keys=True))
    else:
        print(json.dumps(execute(bool(argv)), allow_nan=False))
    return 0

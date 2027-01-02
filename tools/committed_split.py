#!/usr/bin/env python3
"""One-shot eligibility and Git-committed approval gate for committed256.

This module reads source data only when ``--eligibility-only`` is explicitly
run. It never initializes a model, trains, scores, or launches an experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

from count_unigram_committed256_split import filter_candidates, select_first
from model_bpb import validate_token_bytes

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
BASE = Path(os.environ['NANOFORGE_DATA_ROOT'])
HOLDOUT = Path(os.environ['NANOFORGE_HOLDOUT_DIR'])
PINNED = PROJECT / 'nanochat-pinned'
TOKENIZER_DIR = BASE / 'tokenizer'
SHARD_00000 = BASE / 'base_data_climbmix/shard_00000.parquet'
SHARD_00001 = HOLDOUT / 'shard_00001.parquet'
SHARD_06542 = BASE / 'base_data_climbmix/shard_06542.parquet'
REGISTER = BASE / 'operations/experiment-register.md'
ATTEMPT = HOLDOUT / 'count-unigram-committed256.attempt.json'
MANIFEST = ROOT / 'studies/count-unigram-committed256/ordered-identities.json'
APPROVAL = ROOT / 'studies/count-unigram-committed256/approval.json'
PIN = '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd'
SEEDS = (78101, 78102, 78103)
TRAIN_GROUP, EVAL_GROUP = 54, 55
TRAIN_COUNT, EVAL_COUNT, WIDTH, VOCAB = 512, 256, 65, 32768
EXPECTED = {
    'gpt.py': '8cdedc2e418b9d4dc45884e07f59904fcdec066bb3d76664b2adf2d415f704e3',
    'optim.py': '7c9b714c6f76e3a9d50fc530044b2767d0cd89391237e609548f1cd730afed8f',
    'dataloader.py': '5cc72d7207931f112d685ba8e04c112e1a4ab7756dbbb29b95bdb4908a21864d',
    'tokenizer.py': 'e6f12cb88fead3e6d0d45a7dd2af4192280712d92bfde83e2399cc4b3a0860fb',
    'tokenizer.pkl': '600f65d38c0e5df0bc32e192d6936a84b8309a0f9fa5361d8849a0e059c986b9',
    'token_bytes.pt': '06cde32ebf11307d4265dfaa164e596597bdbc552c7845686ca81b29d8a89baf',
    'shard_00001.parquet': 'd4cfe1de19f4fd976022a9047458655968bc5583582ec5fa714801ec2be2c93c',
    'shard_00000.parquet': '054ddbd98abf30d773c54de578fc9d579bafeb6c14e04e97bd36aa90e825bf9b',
    'shard_06542.parquet': '769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94',
}
MAX_HOST_BYTES = 64 * (1 << 30)
_ELIGIBILITY_SECONDS = None


def _check_memory_limit() -> int:
    """Fail eligibility when this process exceeds the frozen host-memory cap."""
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform != 'darwin':
        rss *= 1024
    if rss > MAX_HOST_BYTES:
        raise RuntimeError('eligibility exceeded the frozen 64-GiB host process memory limit')
    return rss


def eligibility_seconds() -> float:
    """Return elapsed eligibility setup, census, selection, and manifest-output time."""
    if _ELIGIBILITY_SECONDS is None:
        raise RuntimeError('eligibility has not completed')
    return _ELIGIBILITY_SECONDS


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def _git(*args: str) -> str:
    return subprocess.run(['git', '-C', str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def _claim_attempt() -> str:
    """Exclusively claim the sole attempt before opening any eligibility input."""
    HOLDOUT.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(ATTEMPT, flags, 0o600)
    payload = (json.dumps({'study_id': 'count-unigram-committed256', 'claimed_unix': time.time(),
                           'head': _git('rev-parse', 'HEAD'), 'state': 'eligibility-started'},
                          sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(payload)


def _scan_assignment_text(text: str) -> tuple[set[int], set[tuple[str, int]]]:
    seeds: set[int] = set()
    selectors: set[tuple[str, int]] = set()
    shards = list(re.finditer(r'\b(shard_[0-9]{5}\.parquet)\b', text, re.I))
    for match in re.finditer(r'\bseeds?\b', text, re.I):
        fragment = text[match.end():match.end() + 500]
        for first, last in re.findall(r'(?<![0-9])([0-9]{5})(?:\s*(?:–|-|through|to)\s*([0-9]{5}))?(?![0-9])', fragment, re.I):
            low = int(first)
            seeds.add(low)
            if last and low <= int(last) and int(last) - low <= 100:
                seeds.update(range(low, int(last) + 1))
    selector_pattern = re.compile(r'\b(?:row[ _-]?groups?|groups?)\s*[:=]?\s*(\d{1,3})(?:\s*(?::|–|-)\s*(\d{1,3}))?', re.I)
    for match in selector_pattern.finditer(text):
        preceding_shards = [shard for shard in shards if shard.start() < match.start()]
        if not preceding_shards:
            continue
        shard = preceding_shards[-1].group(1)
        low = int(match.group(1))
        high = int(match.group(2)) if match.group(2) else low
        if low <= high and high - low <= 100:
            selectors.update((shard, group) for group in range(low, high + 1))
    for match in re.finditer(r'\bselectors?\b\s*[:=]?\s*[\[(]([^\])]{0,500})[\])]', text, re.I):
        preceding_shards = [shard for shard in shards if shard.start() < match.start()]
        if preceding_shards:
            shard = preceding_shards[-1].group(1)
            selectors.update((shard, int(value)) for value in
                             re.findall(r'\brow[ _-]?group\s*[:=]?\s*(\d{1,3})\b', match.group(1), re.I))
    for match in re.finditer(r'\bgroups?\s*[:=]?\s*((?:\d{1,3}\s*,\s*)+\d{1,3})', text, re.I):
        preceding_shards = [shard for shard in shards if shard.start() < match.start()]
        if preceding_shards:
            shard = preceding_shards[-1].group(1)
            selectors.update((shard, int(value)) for value in re.findall(r'\d{1,3}', match.group(1)))
    return seeds, selectors


def _assignment_conflicts(candidate_seeds, candidate_selectors, prior_seeds, prior_selectors):
    return sorted(set(candidate_seeds) & set(prior_seeds)), sorted(set(candidate_selectors) & set(prior_selectors))


def _inventory() -> tuple[set[int], set[tuple[str, int]]]:
    """Return explicit reservations after checking every cited source digest."""
    inventory_path = ROOT / 'studies/count-unigram-committed256/assignment-inventory.json'
    reviewed = json.loads(inventory_path.read_text(encoding='utf-8'))
    if reviewed.get('schema') != 'nanoforge-reviewed-assignment-inventory-v2':
        raise RuntimeError('reviewed assignment inventory schema mismatch')
    sources = {record['path']: record for record in reviewed.get('sources', [])}
    if len(sources) != len(reviewed.get('sources', [])):
        raise RuntimeError('assignment inventory has duplicate sources')
    if 'external:operations/experiment-register.md' not in sources:
        raise RuntimeError('assignment inventory omits external experiment register')
    for source, record in sources.items():
        path = REGISTER if source.startswith('external:') else ROOT / source
        if not path.is_file() or file_sha(path) != record.get('sha256'):
            raise RuntimeError(f'assignment source is missing or stale: {source}')
        if not record.get('revision'):
            raise RuntimeError(f'assignment source lacks revision provenance: {source}')
    used_seeds: set[int] = set()
    used_selectors: set[tuple[str, int]] = set()
    assignments = reviewed.get('assignments', [])
    if not assignments:
        raise RuntimeError('assignment ledger is empty')
    for assignment in assignments:
        cited = [part.split(':', 2)[0] + ':' + part.split(':', 2)[1]
                 if part.startswith('external:') else part.split(':', 1)[0]
                 for part in assignment.get('evidence', '').split('; ')]
        if not cited or any(path not in sources for path in cited):
            raise RuntimeError(f"assignment citations are unresolved: {assignment.get('id')}")
        seeds, selectors = assignment.get('seeds'), assignment.get('selectors')
        if not isinstance(seeds, list) or not isinstance(selectors, list) or not assignment.get('status'):
            raise RuntimeError(f"assignment record is incomplete: {assignment.get('id')}")
        if any(type(seed) is not int or seed < 0 for seed in seeds):
            raise RuntimeError(f"assignment has invalid seed: {assignment.get('id')}")
        for selector in selectors:
            if (set(selector) != {'shard', 'row_group', 'role'}
                    or not re.fullmatch(r'shard_[0-9]{5}\.parquet', selector['shard'])
                    or type(selector['row_group']) is not int or selector['row_group'] < 0):
                raise RuntimeError(f"assignment selector is unresolved: {assignment.get('id')}")
        used_seeds.update(seeds)
        used_selectors.update((selector['shard'], selector['row_group']) for selector in selectors)
    return used_seeds, used_selectors


def _eligibility_prerequisites() -> tuple[set[int], set[tuple[str, int]]]:
    """Check input-free readiness and complete history before exclusive claim."""
    for name in ('NANOFORGE_DATA_ROOT', 'NANOFORGE_HOLDOUT_DIR'):
        if not os.environ.get(name):
            raise RuntimeError(f'required environment variable is missing: {name}')
    driver_path = ROOT / 'tools/count_unigram_committed256.py'
    spec = importlib.util.spec_from_file_location('committed256_readiness', driver_path)
    if spec is None or spec.loader is None:
        raise RuntimeError('committed measurement driver cannot be loaded')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    if driver.readiness().get('ready_for_eligibility_checks') is not True:
        raise RuntimeError('input-free driver readiness did not pass')
    for relative in ('tools/count_unigram_committed256.py', 'tools/committed_split.py',
                     'tools/count_unigram_committed256_split.py',
                     'studies/count-unigram-committed256/assignment-inventory.json'):
        _committed_file(ROOT / relative)
    subprocess.run(['lake', 'env', 'lean', 'studies/count-unigram-committed256/OnlineTeacherTiming.lean'],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    used_seeds, used_selectors = _inventory()
    candidates = {('shard_00001.parquet', TRAIN_GROUP), ('shard_00001.parquet', EVAL_GROUP)}
    reused_seeds, reused_selectors = _assignment_conflicts(SEEDS, candidates, used_seeds, used_selectors)
    if reused_seeds or reused_selectors:
        raise RuntimeError(f'candidate assignments are not fresh: seeds={reused_seeds}, selectors={reused_selectors}')
    return used_seeds, used_selectors




def _input_fingerprints() -> dict[str, str]:
    revision = _git('-C', str(PINNED), 'rev-parse', 'HEAD')
    if revision != PIN:
        raise RuntimeError(f'pinned nanochat revision mismatch: {revision}')
    paths = {
        'gpt.py': PINNED / 'nanochat/gpt.py', 'optim.py': PINNED / 'nanochat/optim.py',
        'dataloader.py': PINNED / 'nanochat/dataloader.py', 'tokenizer.py': PINNED / 'nanochat/tokenizer.py',
        'tokenizer.pkl': TOKENIZER_DIR / 'tokenizer.pkl', 'token_bytes.pt': TOKENIZER_DIR / 'token_bytes.pt',
        'shard_00001.parquet': SHARD_00001,
        'shard_00000.parquet': SHARD_00000, 'shard_06542.parquet': SHARD_06542,
    }
    actual = {name: file_sha(path) for name, path in paths.items()}
    if actual != EXPECTED:
        raise RuntimeError('a frozen source, tokenizer, token-byte, or historical shard fingerprint changed')
    return actual


def _text_rows(parquet, group: int) -> list[str]:
    return parquet.read_row_group(group, columns=['text']).column('text').to_pylist()


def _eligible_rows(rows, tokenizer, excluded_text, excluded_tokens, selected_text, selected_tokens,
                   deadline: float | None = None, decisions=None):
    text_seen: set[str] = set()
    token_seen: set[str] = set()

    def encoded_rows():
        for row_index, text in enumerate(rows):
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError('eligibility exceeded the frozen 7200-second duration limit')
            _check_memory_limit()
            ids = [int(token) for token in tokenizer.encode(text, num_threads=1)]
            text_hash = sha(text.encode('utf-8'))
            reasons = []
            token_hash = sha(canonical(ids[:WIDTH])) if len(ids) >= WIDTH else None
            if text_hash in text_seen:
                reasons.append('duplicate_candidate_text')
            else:
                text_seen.add(text_hash)
                if len(ids) < WIDTH:
                    reasons.append('shorter_than_token_width')
                if text_hash in excluded_text:
                    reasons.append('prior_text_overlap')
                if token_hash is not None and token_hash in excluded_tokens:
                    reasons.append('prior_token_prefix_overlap')
                if text_hash in selected_text:
                    reasons.append('earlier_split_text_overlap')
                if token_hash is not None and token_hash in selected_tokens:
                    reasons.append('earlier_split_token_prefix_overlap')
                if token_hash is not None and token_hash in token_seen:
                    reasons.append('duplicate_candidate_token_prefix')
                if token_hash is not None and not reasons:
                    token_seen.add(token_hash)
            if decisions is not None:
                decisions.append({'row_index': row_index, 'text_sha256': text_hash,
                                  'token_ids_65_sha256': token_hash,
                                  'accepted': not reasons,
                                  'reasons': reasons or ['first_eligible_candidate']})
            yield text, ids

    census_text: set[str] = set()
    eligible = filter_candidates(encoded_rows(), excluded_text, excluded_tokens, census_text,
                                 selected_text, selected_tokens)
    return eligible, census_text


def _make_manifest(deadline: float, attempt_sha256: str) -> dict:
    _check_memory_limit()
    used_seeds, used_selectors = _inventory()
    candidate_selectors = {('shard_00001.parquet', TRAIN_GROUP), ('shard_00001.parquet', EVAL_GROUP)}
    reused_seeds, reused_selectors = _assignment_conflicts(SEEDS, candidate_selectors,
                                                            used_seeds, used_selectors)
    if reused_seeds or reused_selectors:
        raise RuntimeError(f'candidate assignments are not fresh: seeds={reused_seeds}, selectors={reused_selectors}')

    fingerprints = _input_fingerprints()
    sys.path.insert(0, str(PINNED))
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(str(TOKENIZER_DIR))
    token_bytes = torch.load(TOKENIZER_DIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    if tuple(token_bytes.shape) != (VOCAB,) or token_bytes.device.type != 'cpu':
        raise RuntimeError('token-byte table must be a CPU vector of length 32768')
    if token_bytes.dtype not in (torch.int32, torch.int64):
        raise RuntimeError('token-byte table must have integer dtype')
    token_bytes = validate_token_bytes(token_bytes, VOCAB,
                                       {tokenizer.encode_special(t) for t in tokenizer.get_special_tokens()})
    token_bytes = token_bytes.to(dtype=torch.long, device='cpu')

    historical_text: set[str] = set()
    historical_tokens: set[str] = set()
    census = {}
    for name, path in (('shard_00000.parquet', SHARD_00000), ('shard_06542.parquet', SHARD_06542)):
        parquet = pq.ParquetFile(path)
        text_ids, token_ids, count = set(), set(), 0
        for group in range(parquet.num_row_groups):
            rows = _text_rows(parquet, group)
            eligible, texts = _eligible_rows(rows, tokenizer, set(), set(), set(), set(), deadline)
            text_ids.update(texts)
            token_ids.update(row[4] for row in eligible)
            count += len(rows)
        historical_text.update(text_ids)
        historical_tokens.update(token_ids)
        census[name] = {'row_groups': parquet.num_row_groups, 'rows': count,
                        'text_identity_sha256': sha(canonical(sorted(text_ids))),
                        'token_identity_sha256': sha(canonical(sorted(token_ids)))}

    current = pq.ParquetFile(SHARD_00001)
    if current.num_row_groups <= EVAL_GROUP:
        raise RuntimeError('candidate shard does not contain both frozen row groups')
    other_text, other_tokens = set(), set()
    other_rows = 0
    other_groups = 0
    for group in range(current.num_row_groups):
        if group in {TRAIN_GROUP, EVAL_GROUP}:
            continue
        rows = _text_rows(current, group)
        eligible, text_ids = _eligible_rows(rows, tokenizer, set(), set(), set(), set(), deadline)
        other_text.update(text_ids)
        other_tokens.update(row[4] for row in eligible)
        other_rows += len(rows)
        other_groups += 1
    historical_text.update(other_text)
    historical_tokens.update(other_tokens)
    census['shard_00001_other_groups'] = {
        'row_groups': current.num_row_groups, 'row_groups_censused': other_groups,
        'rows': other_rows,
        'text_identity_sha256': sha(canonical(sorted(other_text))),
        'token_identity_sha256': sha(canonical(sorted(other_tokens))),
    }

    selected_text: set[str] = set()
    selected_tokens: set[str] = set()
    chosen = {}
    candidate_prefix = {}
    for name, group, target in (('train', TRAIN_GROUP, TRAIN_COUNT), ('eval', EVAL_GROUP, EVAL_COUNT)):
        rows = _text_rows(current, group)
        decisions = []
        eligible, _ = _eligible_rows(rows, tokenizer, historical_text, historical_tokens,
                                     selected_text, selected_tokens, deadline, decisions)
        selected = select_first(eligible, target, selected_text, selected_tokens)
        chosen[name] = [{'row_index': row[0], 'text_sha256': row[3],
                         'token_ids_65_sha256': row[4]} for row in selected]
        accepted_through = selected[-1][0]
        candidate_prefix[name] = [decision for decision in decisions
                                  if decision['row_index'] <= accepted_through]

    token_special = {tokenizer.encode_special(t) for t in tokenizer.get_special_tokens()}
    zero_ids = set((token_bytes == 0).nonzero().reshape(-1).tolist())
    if zero_ids != token_special:
        raise RuntimeError('zero-byte token IDs do not exactly match tokenizer special IDs')
    return {
        'study_id': 'count-unigram-committed256', 'pinned_revision': PIN,
        'seeds': list(SEEDS), 'selectors': {
            'train': {'shard': 'shard_00001.parquet', 'row_group': TRAIN_GROUP, 'documents': TRAIN_COUNT},
            'eval': {'shard': 'shard_00001.parquet', 'row_group': EVAL_GROUP, 'documents': EVAL_COUNT}},
        'fingerprints': fingerprints,
        'census_fingerprints': {'shard_00000.parquet': fingerprints['shard_00000.parquet'],
                                'shard_06542.parquet': fingerprints['shard_06542.parquet']},
        'census': census, 'exclusion_census_complete': True,
        'inventory': {'used_seed_count': len(used_seeds), 'used_selector_count': len(used_selectors),
                      'sha256': sha(canonical({'seeds': sorted(used_seeds),
                                               'selectors': sorted(used_selectors)})),
                      'reviewed_inventory_sha256': file_sha(ROOT / 'studies/count-unigram-committed256/assignment-inventory.json')},
        'frozen_sources': {name: file_sha(ROOT / path) for name, path in {
            'eligibility': 'tools/committed_split.py',
            'filter': 'tools/count_unigram_committed256_split.py',
            'inventory': 'studies/count-unigram-committed256/assignment-inventory.json',
        }.items()},
        'frozen_code_revision': _git('rev-parse', 'HEAD'),
        'exclusive_attempt_sha256': attempt_sha256,
        'candidate_census_coverage': {'shard_00000.parquet': 'all_row_groups_all_rows',
                                      'shard_06542.parquet': 'all_row_groups_all_rows',
                                      'shard_00001.parquet': f'all_except_candidate_groups_{TRAIN_GROUP}_{EVAL_GROUP}'},
        'tokenizer': {'vocab_size': VOCAB, 'special_ids': sorted(token_special),
                      'token_bytes_sha256': fingerprints['token_bytes.pt']},
        'ordered_identities': chosen,
        'candidate_prefix': candidate_prefix,
    }


def eligibility_preflight() -> dict:
    global _ELIGIBILITY_SECONDS
    started = time.monotonic()
    deadline = started + 7200
    try:
        _eligibility_prerequisites()
        attempt_sha256 = _claim_attempt()
        _check_memory_limit()
        manifest = _make_manifest(deadline, attempt_sha256)
        if time.monotonic() > deadline:
            raise RuntimeError('eligibility exceeded the frozen 7200-second duration limit')
        _ELIGIBILITY_SECONDS = time.monotonic() - started
        manifest['eligibility_elapsed_seconds'] = _ELIGIBILITY_SECONDS
        manifest['host_memory_high_water_bytes'] = _check_memory_limit()
        payload = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False).encode('utf-8') + b'\n'
        if MANIFEST.exists():
            raise RuntimeError('ordered identity manifest already exists; one-shot eligibility cannot overwrite it')
        with MANIFEST.open('xb') as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        _check_memory_limit()
        _ELIGIBILITY_SECONDS = time.monotonic() - started
        return {'status': 'eligibility_complete', 'manifest_sha256': sha(payload),
                'train_documents': TRAIN_COUNT, 'eval_documents': EVAL_COUNT,
                'eligibility_seconds': _ELIGIBILITY_SECONDS}
    except BaseException:
        _ELIGIBILITY_SECONDS = time.monotonic() - started
        raise


def _committed_file(path: Path) -> bytes:
    relative = path.relative_to(ROOT).as_posix()
    if relative not in _git('ls-files', '--error-unmatch', relative).splitlines():
        raise RuntimeError(f'{relative} is not Git-tracked')
    committed = subprocess.run(['git', '-C', str(ROOT), 'show', f'HEAD:{relative}'],
                               check=True, capture_output=True).stdout
    if path.read_bytes() != committed:
        raise RuntimeError(f'{relative} differs from its committed Git blob')
    return committed


def validate_approval(approval: dict, manifest_bytes: bytes) -> None:
    """Require an independent reviewer to approve the exact committed manifest."""
    if not isinstance(approval, dict) or approval.get('study_id') != 'count-unigram-committed256':
        raise RuntimeError('approval study identity mismatch')
    if approval.get('approved') is not True or approval.get('independent') is not True:
        raise RuntimeError('independent review has not approved the manifest')
    reviewer, author = approval.get('reviewer'), approval.get('author')
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise RuntimeError('approval reviewer identity is required')
    if not isinstance(author, str) or not author.strip():
        raise RuntimeError('approval author identity is required')
    if reviewer.strip() == author.strip():
        raise RuntimeError('approval reviewer must differ from author')
    if approval.get('manifest_sha256') != sha(manifest_bytes):
        raise RuntimeError('approval does not bind the exact ordered manifest SHA256')
    if set(approval) != {'study_id', 'approved', 'independent', 'reviewer', 'author', 'manifest_sha256'}:
        raise RuntimeError('approval file contains unexpected fields')


def _approved_manifest() -> dict:
    manifest_bytes = _committed_file(MANIFEST)
    approval = json.loads(_committed_file(APPROVAL))
    validate_approval(approval, manifest_bytes)
    manifest = json.loads(manifest_bytes)
    if manifest.get('study_id') != 'count-unigram-committed256':
        raise RuntimeError('approved manifest study identity mismatch')
    if manifest.get('exclusion_census_complete') is not True:
        raise RuntimeError('approved manifest does not certify a complete historical census')
    if set(manifest.get('census', {})) != {
        'shard_00000.parquet', 'shard_06542.parquet', 'shard_00001_other_groups'}:
        raise RuntimeError('approved manifest historical census inventory is incomplete')
    if manifest.get('census_fingerprints') != {
        'shard_00000.parquet': manifest.get('fingerprints', {}).get('shard_00000.parquet'),
        'shard_06542.parquet': manifest.get('fingerprints', {}).get('shard_06542.parquet'),
    }:
        raise RuntimeError('approved manifest census fingerprints do not match its inputs')
    if type(manifest.get('eligibility_elapsed_seconds')) not in (int, float) or manifest['eligibility_elapsed_seconds'] <= 0:
        raise RuntimeError('approved manifest has invalid eligibility elapsed time')
    if type(manifest.get('host_memory_high_water_bytes')) is not int or manifest['host_memory_high_water_bytes'] <= 0:
        raise RuntimeError('approved manifest has invalid host-memory high-water')
    if not ATTEMPT.is_file() or sha(ATTEMPT.read_bytes()) != manifest.get('exclusive_attempt_sha256'):
        raise RuntimeError('approved manifest does not bind the exclusive eligibility attempt')
    return manifest


def _validate_deterministic_selection(approved: dict, recomputed: dict) -> None:
    for field in ('census', 'candidate_census_coverage', 'inventory',
                  'ordered_identities', 'candidate_prefix', 'census_fingerprints'):
        if recomputed[field] != approved.get(field):
            raise RuntimeError(f'approved {field} differs from deterministic eligibility recomputation')


def validate_split_tensors(train: torch.Tensor, evaluate: torch.Tensor,
                           token_bytes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate the CPU tensor contract returned to the model driver."""
    expected = ((train, (TRAIN_COUNT, WIDTH)), (evaluate, (EVAL_COUNT, WIDTH)),
                (token_bytes, (VOCAB,)))
    for tensor, shape in expected:
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu':
            raise RuntimeError('approved split tensors must be CPU torch tensors')
        if tensor.dtype != torch.long or tuple(tensor.shape) != shape:
            raise RuntimeError(f'approved split tensor must be torch.long with shape {shape}')
    if ((train < 0) | (train >= VOCAB)).any() or ((evaluate < 0) | (evaluate >= VOCAB)).any():
        raise RuntimeError('approved split contains token IDs outside the vocabulary')
    if (token_bytes < 0).any():
        raise RuntimeError('approved token-byte table contains negative values')
    return train, evaluate, token_bytes


def load_approved_split() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Revalidate Git-approved ordered identities and inputs, returning CPU tensors.

    Returns ``(train, eval, token_bytes)`` as ``torch.long`` tensors shaped
    ``[512, 65]``, ``[256, 65]``, and ``[32768]``. This function does not train
    or score. Eligibility must already have claimed the exclusive attempt.
    """
    if not ATTEMPT.is_file():
        raise RuntimeError('exclusive eligibility attempt record is absent')
    manifest = _approved_manifest()
    if sha(ATTEMPT.read_bytes()) != manifest.get('exclusive_attempt_sha256'):
        raise RuntimeError('approved manifest does not bind the exclusive eligibility attempt')
    frozen_revision = manifest.get('frozen_code_revision')
    source_paths = {
        'eligibility': 'tools/committed_split.py',
        'filter': 'tools/count_unigram_committed256_split.py',
        'inventory': 'studies/count-unigram-committed256/assignment-inventory.json',
    }
    for name, relative in source_paths.items():
        frozen_source = subprocess.run(
            ['git', '-C', str(ROOT), 'show', f'{frozen_revision}:{relative}'],
            check=True, capture_output=True).stdout
        if sha(frozen_source) != manifest.get('frozen_sources', {}).get(name):
            raise RuntimeError(f'frozen {name} source digest differs from approved manifest')
        if (ROOT / relative).read_bytes() != frozen_source:
            raise RuntimeError(f'{name} source differs from its frozen manifest revision')
    if manifest.get('seeds') != list(SEEDS) or manifest.get('selectors') != {
        'train': {'shard': 'shard_00001.parquet', 'row_group': TRAIN_GROUP, 'documents': TRAIN_COUNT},
        'eval': {'shard': 'shard_00001.parquet', 'row_group': EVAL_GROUP, 'documents': EVAL_COUNT}}:
        raise RuntimeError('approved ordered assignment does not match frozen protocol')
    if _input_fingerprints() != manifest.get('fingerprints'):
        raise RuntimeError('approved inputs changed after identity review')
    sys.path.insert(0, str(PINNED))
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer
    tokenizer = RustBPETokenizer.from_directory(str(TOKENIZER_DIR))
    special = {tokenizer.encode_special(t) for t in tokenizer.get_special_tokens()}
    if tokenizer.get_vocab_size() != VOCAB or manifest.get('tokenizer') != {
        'vocab_size': VOCAB, 'special_ids': sorted(special),
        'token_bytes_sha256': manifest['fingerprints']['token_bytes.pt'],
    }:
        raise RuntimeError('approved tokenizer vocabulary or special IDs changed')
    token_bytes = torch.load(TOKENIZER_DIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    token_bytes = validate_token_bytes(token_bytes, VOCAB, special).to(dtype=torch.long, device='cpu')
    recomputed = _make_manifest(time.monotonic() + 7200,
                                manifest['exclusive_attempt_sha256'])
    _validate_deterministic_selection(manifest, recomputed)
    train, evaluate = [], []
    seen_text, seen_tokens = set(), set()
    parquet = pq.ParquetFile(SHARD_00001)
    for name, group, count, destination in (('train', TRAIN_GROUP, TRAIN_COUNT, train),
                                             ('eval', EVAL_GROUP, EVAL_COUNT, evaluate)):
        rows = _text_rows(parquet, group)
        identities = manifest['ordered_identities'][name]
        if len(identities) != count:
            raise RuntimeError(f'{name} approved identity count mismatch')
        previous = -1
        for identity in identities:
            row = identity['row_index']
            if type(row) is not int or row <= previous or row >= len(rows):
                raise RuntimeError(f'{name} approved row order is invalid')
            previous = row
            text = rows[row]
            ids = [int(x) for x in tokenizer.encode(text, num_threads=1)]
            if len(ids) < WIDTH or any(x < 0 or x >= VOCAB for x in ids):
                raise RuntimeError(f'{name} approved row has invalid tokenization')
            text_hash, token_hash = sha(text.encode('utf-8')), sha(canonical(ids[:WIDTH]))
            if text_hash != identity['text_sha256'] or token_hash != identity['token_ids_65_sha256']:
                raise RuntimeError(f'{name} ordered identity changed at row {row}')
            if text_hash in seen_text or token_hash in seen_tokens:
                raise RuntimeError('approved splits overlap by text or first-65 token identity')
            seen_text.add(text_hash)
            seen_tokens.add(token_hash)
            destination.append(ids[:WIDTH])
    return validate_split_tensors(torch.tensor(train, dtype=torch.long, device='cpu'),
                                  torch.tensor(evaluate, dtype=torch.long, device='cpu'),
                                  token_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eligibility-only', action='store_true',
                        help='claim the sole eligibility attempt and produce ordered identities')
    args = parser.parse_args()
    if not args.eligibility_only:
        parser.error('only --eligibility-only is supported; this command never launches training')
    print(json.dumps(eligibility_preflight(), sort_keys=True))


if __name__ == '__main__':
    main()

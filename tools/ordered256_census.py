"""Deterministic corpus census for the ordered256 eligibility callback."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

from model_bpb import validate_token_bytes

ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT.parent / 'nanochat-pinned'
PIN = '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd'
TRAIN_GROUP, EVAL_GROUP = 60, 61
TRAIN_COUNT, EVAL_COUNT, WIDTH, VOCAB = 512, 256, 65, 32768
MAX_HOST_BYTES = 64 * (1 << 30)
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


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError('ordered256 census exceeded the shared monotonic deadline')


def _check_memory_limit() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform != 'darwin':
        rss *= 1024
    if rss > MAX_HOST_BYTES:
        raise RuntimeError('ordered256 census exceeded the frozen 64-GiB host process memory limit')
    return rss


def _hash_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError('corpus text must be a string')
    return _sha(text.encode('utf-8'))


def _validate_ids(ids, row_index: int) -> list[int]:
    ids = list(ids)
    if any(type(token) is not int or token < 0 or token >= VOCAB for token in ids):
        raise ValueError(f'token ID out of bounds or non-integer at row {row_index}')
    return ids


def _read_group(parquet, group: int) -> list[str]:
    return parquet.read_row_group(group, columns=['text']).column('text').to_pylist()


def _read_checked_group(parquet, group: int, source: str) -> list[str]:
    rows = _read_group(parquet, group)
    if len(rows) != parquet.metadata.row_group(group).num_rows:
        raise RuntimeError(f'{source} row group {group} row count differs from parquet metadata')
    return rows


def _identity_hashes(rows: list[str], tokenizer, deadline: float) -> tuple[set[str], set[str], str]:
    texts: set[str] = set()
    prefixes: set[str] = set()
    ordered = hashlib.sha256()
    encoded = tokenizer.encode(rows, num_threads=1)
    if len(encoded) != len(rows):
        raise RuntimeError('tokenizer batch row count does not match parquet row count')
    for row_index, (text, raw_ids) in enumerate(zip(rows, encoded)):
        _check_deadline(deadline)
        text_hash = _hash_text(text)
        texts.add(text_hash)
        ids = _validate_ids(raw_ids, row_index)
        prefix_hash = _sha(_canonical(ids[:WIDTH])) if len(ids) >= WIDTH else None
        if prefix_hash is not None:
            prefixes.add(prefix_hash)
        ordered.update(_canonical([row_index, text_hash, prefix_hash]) + b'\n')
    return texts, prefixes, ordered.hexdigest()


def _census_group(rows: list[str], tokenizer, excluded_text: set[str],
                  excluded_prefix: set[str], selected_text: set[str],
                  selected_prefix: set[str], target: int, split: str,
                  deadline: float) -> tuple[list[list[int]], list[dict], dict[str, str]]:
    text_seen: set[str] = set()
    prefix_seen: set[str] = set()
    decisions: list[dict] = []
    selected: list[list[int]] = []
    encoded = tokenizer.encode(rows, num_threads=1)
    if len(encoded) != len(rows):
        raise RuntimeError('tokenizer batch row count does not match parquet row count')
    for row_index, (text, raw_ids) in enumerate(zip(rows, encoded)):
        _check_deadline(deadline)
        text_hash = _hash_text(text)
        ids = _validate_ids(raw_ids, row_index)
        prefix_hash = _sha(_canonical(ids[:WIDTH])) if len(ids) >= WIDTH else None
        reasons = []
        if text_hash in text_seen:
            reasons.append('duplicate_candidate_text')
        else:
            text_seen.add(text_hash)
            if len(ids) < WIDTH:
                reasons.append('shorter_than_token_width')
            if text_hash in excluded_text:
                reasons.append('prior_text_overlap')
            if prefix_hash is not None and prefix_hash in excluded_prefix:
                reasons.append('prior_token_prefix_overlap')
            if text_hash in selected_text:
                reasons.append('earlier_split_text_overlap')
            if prefix_hash is not None and prefix_hash in selected_prefix:
                reasons.append('earlier_split_token_prefix_overlap')
            if prefix_hash is not None and prefix_hash in prefix_seen:
                reasons.append('duplicate_candidate_token_prefix')
            if prefix_hash is not None:
                prefix_seen.add(prefix_hash)
        accepted = not reasons and len(selected) < target
        if accepted:
            selected_text.add(text_hash)
            selected_prefix.add(prefix_hash)
            selected.append(ids[:WIDTH])
        elif not reasons:
            reasons.append('eligible_after_selection_limit')
        decisions.append({'row_index': row_index, 'text_sha256': text_hash,
                          'token_ids_65_sha256': prefix_hash,
                          'accepted': accepted,
                          'reasons': reasons or ['first_eligible_candidate']})
    if len(selected) != target:
        raise RuntimeError(f'{split} selection needs {target} rows, found {len(selected)}')
    selected_identities = [
        {'row_index': decision['row_index'], 'text_sha256': decision['text_sha256'],
         'token_ids_65_sha256': decision['token_ids_65_sha256']}
        for decision in decisions if decision['accepted']
    ]
    return selected, decisions, selected_identities


def census(data_root: Path, holdout: Path, deadline: float) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Census frozen source rows and return receipt, train, eval, and token bytes.

    The caller must have durably claimed the one-shot attempt and completed its
    provenance inventory before calling. No claim, inventory, or approval files
    are read or written here. ``deadline`` is an absolute ``time.monotonic()``
    deadline. Receipt identities contain hashes only, never corpus text.
    """
    data_root, holdout = Path(data_root), Path(holdout)
    tokenizer_dir = data_root / 'tokenizer'
    paths = {
        'gpt.py': PINNED / 'nanochat/gpt.py',
        'optim.py': PINNED / 'nanochat/optim.py',
        'dataloader.py': PINNED / 'nanochat/dataloader.py',
        'tokenizer.py': PINNED / 'nanochat/tokenizer.py',
        'tokenizer.pkl': tokenizer_dir / 'tokenizer.pkl',
        'token_bytes.pt': tokenizer_dir / 'token_bytes.pt',
        'shard_00001.parquet': holdout / 'shard_00001.parquet',
        'shard_00000.parquet': data_root / 'base_data_climbmix/shard_00000.parquet',
        'shard_06542.parquet': data_root / 'base_data_climbmix/shard_06542.parquet',
    }
    _check_deadline(deadline)
    revision = subprocess.run(
        ['git', '-C', str(PINNED), 'rev-parse', 'HEAD'], check=True,
        capture_output=True, text=True).stdout.strip()
    if revision != PIN:
        raise RuntimeError(f'pinned nanochat revision mismatch: {revision}')
    fingerprints = {name: _file_sha(path) for name, path in paths.items()}
    if fingerprints != EXPECTED:
        raise RuntimeError('a frozen source, tokenizer, token-byte, or corpus fingerprint changed')

    sys.path.insert(0, str(PINNED))
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(str(tokenizer_dir))
    if tokenizer.get_vocab_size() != VOCAB:
        raise RuntimeError('tokenizer vocabulary size mismatch')
    special_ids = {tokenizer.encode_special(token) for token in tokenizer.get_special_tokens()}
    token_bytes = torch.load(tokenizer_dir / 'token_bytes.pt', map_location='cpu', weights_only=True)
    if (not isinstance(token_bytes, torch.Tensor) or token_bytes.device.type != 'cpu'
            or tuple(token_bytes.shape) != (VOCAB,)
            or token_bytes.dtype not in (torch.int32, torch.int64)):
        raise RuntimeError('token-byte table must be a CPU integer vector of length 32768')
    token_bytes = validate_token_bytes(token_bytes, VOCAB, special_ids).to(dtype=torch.long, device='cpu')

    exclusions_text: set[str] = set()
    exclusions_prefix: set[str] = set()
    exclusion_census: dict[str, dict] = {}
    for name, path in (('shard_00000.parquet', paths['shard_00000.parquet']),
                       ('shard_06542.parquet', paths['shard_06542.parquet'])):
        _check_deadline(deadline)
        _check_memory_limit()
        parquet = pq.ParquetFile(path)
        source_text, source_prefix, row_count, ordered_groups = set(), set(), 0, []
        for group in range(parquet.num_row_groups):
            _check_memory_limit()
            rows = _read_checked_group(parquet, group, name)
            text_ids, prefix_ids, ordered_hash = _identity_hashes(rows, tokenizer, deadline)
            source_text.update(text_ids)
            source_prefix.update(prefix_ids)
            ordered_groups.append([group, ordered_hash])
            row_count += len(rows)
        if row_count != parquet.metadata.num_rows:
            raise RuntimeError(f'{name} row count differs from parquet metadata')
        exclusions_text.update(source_text)
        exclusions_prefix.update(source_prefix)
        exclusion_census[name] = {'row_groups': parquet.num_row_groups, 'rows': row_count,
                                  'text_identity_sha256': _sha(_canonical(sorted(source_text))),
                                  'token_identity_sha256': _sha(_canonical(sorted(source_prefix))),
                                  'ordered_rows_sha256': _sha(_canonical(ordered_groups))}

    candidates = pq.ParquetFile(paths['shard_00001.parquet'])
    if candidates.num_row_groups <= EVAL_GROUP:
        raise RuntimeError('candidate shard lacks the frozen train and evaluation row groups')
    other_text, other_prefix, other_rows, other_groups, ordered_groups = set(), set(), 0, 0, []
    for group in range(candidates.num_row_groups):
        _check_memory_limit()
        if group in (TRAIN_GROUP, EVAL_GROUP):
            continue
        rows = _read_checked_group(candidates, group, 'shard_00001.parquet')
        text_ids, prefix_ids, ordered_hash = _identity_hashes(rows, tokenizer, deadline)
        other_text.update(text_ids)
        other_prefix.update(prefix_ids)
        ordered_groups.append([group, ordered_hash])
        other_rows += len(rows)
        other_groups += 1
    if other_groups != candidates.num_row_groups - 2:
        raise RuntimeError('shard_00001.parquet exclusion row-group census is incomplete')
    if other_rows != sum(candidates.metadata.row_group(group).num_rows
                         for group in range(candidates.num_row_groups)
                         if group not in (TRAIN_GROUP, EVAL_GROUP)):
        raise RuntimeError('shard_00001.parquet exclusion row count differs from metadata')
    exclusions_text.update(other_text)
    exclusions_prefix.update(other_prefix)
    exclusion_census['shard_00001_other_groups'] = {
        'row_groups': candidates.num_row_groups, 'row_groups_censused': other_groups,
        'rows': other_rows, 'text_identity_sha256': _sha(_canonical(sorted(other_text))),
        'token_identity_sha256': _sha(_canonical(sorted(other_prefix))),
        'ordered_rows_sha256': _sha(_canonical(ordered_groups)),
    }

    train_rows = _read_checked_group(candidates, TRAIN_GROUP, 'shard_00001.parquet')
    eval_rows = _read_checked_group(candidates, EVAL_GROUP, 'shard_00001.parquet')
    if other_rows + len(train_rows) + len(eval_rows) != candidates.metadata.num_rows:
        raise RuntimeError('shard_00001.parquet total row count differs from metadata')
    _check_memory_limit()
    selected_text: set[str] = set()
    selected_prefix: set[str] = set()
    train, train_decisions, train_identities = _census_group(
        train_rows, tokenizer, exclusions_text, exclusions_prefix,
        selected_text, selected_prefix, TRAIN_COUNT, 'train', deadline)
    selected_text.update(decision['text_sha256'] for decision in train_decisions)
    selected_prefix.update(
        decision['token_ids_65_sha256'] for decision in train_decisions
        if decision['token_ids_65_sha256'] is not None
    )
    evaluate, eval_decisions, eval_identities = _census_group(
        eval_rows, tokenizer, exclusions_text, exclusions_prefix,
        selected_text, selected_prefix, EVAL_COUNT, 'eval', deadline)

    receipt = {
        'study_id': 'count-unigram-ordered256',
        'pinned_revision': PIN,
        'fingerprints': fingerprints,
        'selectors': {
            'train': {'shard': 'shard_00001.parquet', 'row_group': TRAIN_GROUP,
                      'documents': TRAIN_COUNT, 'token_width': WIDTH},
            'eval': {'shard': 'shard_00001.parquet', 'row_group': EVAL_GROUP,
                     'documents': EVAL_COUNT, 'token_width': WIDTH},
        },
        'exclusion_census_complete': True,
        'exclusion_census': exclusion_census,
        'ordered_identities': {'train': train_decisions, 'eval': eval_decisions},
        'selected_identities': {'train': train_identities, 'eval': eval_identities},
        'ordered_selection': {
            'train': [{'row_index': row['row_index'], 'text_sha256': row['text_sha256'],
                       'token_ids_65_sha256': row['token_ids_65_sha256']} for row in
                      [decision for decision in train_decisions if decision['accepted']]],
            'eval': [{'row_index': row['row_index'], 'text_sha256': row['text_sha256'],
                      'token_ids_65_sha256': row['token_ids_65_sha256']} for row in
                     [decision for decision in eval_decisions if decision['accepted']]],
        },
    }
    return receipt, torch.tensor(train, dtype=torch.long, device='cpu'), \
        torch.tensor(evaluate, dtype=torch.long, device='cpu'), token_bytes

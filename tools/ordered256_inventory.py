"""Read-only committed-history provenance check for ordered256, called after claim."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

LEDGER_REVISION = 'b09b93b'
HISTORICAL_REGISTER = 'operations/experiment-register-pre-closeout-e21c6798.md'
LIVE_REGISTER = 'operations/experiment-register.md'
STUDY_ID = 'count-unigram-ordered256'
SEEDS = (79101, 79102, 79103)
SELECTORS = (('shard_00001.parquet', 60), ('shard_00001.parquet', 61))
INVENTORY_SCHEMA = 'nanoforge-reviewed-assignment-inventory-v2'


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(['git', '-C', str(root), *args], check=True,
                          capture_output=True).stdout


def _blob(root: Path, revision: str, path: str) -> bytes:
    return _git(root, 'show', f'{revision}:{path}')


def _commit(root: Path, revision: str) -> str:
    return _git(root, 'rev-parse', '--verify', f'{revision}^{{commit}}').decode().strip()


def _json(data: bytes, label: str) -> dict:
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f'{label} is not valid JSON') from error
    if not isinstance(value, dict):
        raise RuntimeError(f'{label} must be a JSON object')
    return value


def _source_bytes(root: Path, data_root: Path, record: dict, revision: str) -> bytes:
    path = record.get('path')
    if not isinstance(path, str) or not path:
        raise RuntimeError('historical source path is missing')
    source_revision = record.get('revision')
    if not isinstance(source_revision, str) or not source_revision:
        raise RuntimeError(f'historical source revision is missing: {path}')
    if path == 'external:' + LIVE_REGISTER:
        # The ledger refers to the register as it existed before closeout.
        data = (data_root / HISTORICAL_REGISTER).read_bytes()
    else:
        if not re.fullmatch('[0-9a-f]{7,40}', source_revision):
            raise RuntimeError(f'invalid historical Git revision: {path}')
        commit = _commit(root, source_revision)
        _git(root, 'merge-base', '--is-ancestor', commit, _commit(root, LEDGER_REVISION))
        data = _blob(root, commit, path)
    digest = record.get('sha256')
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest) or _sha(data) != digest:
        raise RuntimeError(f'historical source digest mismatch: {path}')
    return data


def _assignments(inventory: dict, label: str) -> tuple[set[int], set[tuple[str, int]], list[dict]]:
    if inventory.get('schema') != INVENTORY_SCHEMA:
        raise RuntimeError(f'{label} assignment inventory schema mismatch')
    records = inventory.get('assignments')
    if not isinstance(records, list) or not records:
        raise RuntimeError(f'{label} assignment inventory is empty')
    ids: set[str] = set()
    seeds: set[int] = set()
    selectors: set[tuple[str, int]] = set()
    normalized = []
    for row in records:
        if not isinstance(row, dict):
            raise RuntimeError(f'{label} assignment record is malformed')
        ident, status = row.get('id'), row.get('status')
        if not isinstance(ident, str) or not ident or ident in ids or not isinstance(status, str) or not status:
            raise RuntimeError(f'{label} assignment identity or status is incomplete')
        ids.add(ident)
        row_seeds, row_selectors = row.get('seeds'), row.get('selectors')
        if not isinstance(row_seeds, list) or not isinstance(row_selectors, list):
            raise RuntimeError(f'{label} assignment coverage is incomplete: {ident}')
        if any(type(seed) is not int or seed < 0 for seed in row_seeds):
            raise RuntimeError(f'{label} assignment has invalid seeds: {ident}')
        for selector in row_selectors:
            if (not isinstance(selector, dict)
                    or set(selector) != {'shard', 'row_group', 'role'}
                    or not isinstance(selector['role'], str) or not selector['role'].strip()
                    or not isinstance(selector['shard'], str)
                    or not re.fullmatch(r'shard_[0-9]{5}\.parquet', selector['shard'])
                    or type(selector['row_group']) is not int or selector['row_group'] < 0):
                raise RuntimeError(f'{label} assignment selector is unresolved: {ident}')
            selectors.add((selector['shard'], selector['row_group']))
        seeds.update(row_seeds)
        normalized.append(row)
    return seeds, selectors, normalized


def _verify_ledger(root: Path, data_root: Path, revision: str) -> tuple[dict, dict[str, str]]:
    raw = _blob(root, LEDGER_REVISION, 'studies/count-unigram-committed256/assignment-inventory.json')
    ledger = _json(raw, 'historical assignment ledger')
    sources = ledger.get('sources')
    if not isinstance(sources, list) or not sources:
        raise RuntimeError('historical ledger sources are incomplete')
    source_map = {}
    source_bytes = {}
    for record in sources:
        if not isinstance(record, dict) or not isinstance(record.get('path'), str):
            raise RuntimeError('historical ledger source record is malformed')
        path = record['path']
        if path in source_map:
            raise RuntimeError(f'ambiguous duplicate historical source: {path}')
        source_map[path] = record
        source_bytes[path] = _source_bytes(root, data_root, record, revision)
    if 'external:' + LIVE_REGISTER not in source_map:
        raise RuntimeError('historical ledger omits required register snapshot')
    _, _, assignments = _assignments(ledger, 'historical')
    for row in assignments:
        for citation in row.get('evidence', '').split('; '):
            if not any(citation == path or citation.startswith(path + ':') for path in source_map):
                raise RuntimeError('unresolved historical assignment citation')
    return ledger, {path: _sha(data) for path, data in sorted(source_bytes.items())}


def _reservations(text: str):
    # Downstream records include prose, assignments in drivers and JSON plans.
    seeds, selectors = set(), set()
    for line in text.splitlines():
        if re.search(r'seed', line, re.I):
            seeds.update(map(int, re.findall(r'\b\d{5}\b', line)))
            for lo, hi in re.findall(r'\b(\d{5})\s*(?:-|–|to|through)\s*(\d{5})\b', line):
                seeds.update(range(int(lo), int(hi)+1))
        # An unqualified matching reservation is ambiguous, never free by default.
        shards = set(re.findall(r'shard_(\d{5})\b', line)) or {'00001'}
        for groups in re.findall(r'''(?ix)\b(?:row[ _-]?)?groups?\b["'\s:=\[]*\d{1,3}\b(?:\s*(?:through|to|and|–|-|,|/)\s*\d{1,3}\b)*''', line):
            values = set(map(int, re.findall(r'\d+', groups)))
            for lo, hi in re.findall(r'(\d+)\s*(?:-|–|to|through)\s*(\d+)', groups):
                values.update(range(int(lo), int(hi)+1))
            selectors.update((f'shard_{shard}.parquet', group) for group in values for shard in shards)
    return seeds, selectors


def verify_inventory(root: Path, data_root: Path, revision: str) -> dict:
    """Only the durable claim holder can invoke this check. Bind both register versions."""
    start, target = _commit(root, LEDGER_REVISION), _commit(root, revision)
    _git(root, 'merge-base', '--is-ancestor', start, target)
    ledger, sources = _verify_ledger(root, data_root, target)
    seeds, selectors, _ = _assignments(ledger, 'historical')
    # The parent reservations followed compilation of its historical inventory.
    seeds.update((78101, 78102, 78103))
    selectors.update(('shard_00001.parquet', group) for group in (54, 55))
    register = (data_root / LIVE_REGISTER).read_bytes()
    if not register.strip() or _sha(register) == sources['external:' + LIVE_REGISTER]:
        raise RuntimeError('missing post-closeout register')
    def include(text):
        more_seeds, more_selectors = _reservations(text)
        seeds.update(more_seeds)
        selectors.update(more_selectors)
    include(register.decode())
    versions = {}
    # Look at each changed blob, including deleted reservations and merge resolutions.
    # The current study declares its own conditional inputs. They are not prior use.
    own = {f'plans/{STUDY_ID}.json', f'predictions/{STUDY_ID}/prior.json',
           f'predictions/{STUDY_ID}/forecast.json', 'tools/count_unigram_ordered256.py',
           'tools/ordered256_training.py', 'tools/ordered256_inventory.py',
           'tools/ordered256_census.py'}
    changes = _git(root, 'log', '--no-renames', '-m', '--raw', '--no-abbrev',
                   '--format=', f'{start}..{target}').decode().splitlines()
    for change in changes:
        if not change.strip():
            continue
        meta, path = change.split('\t', 1)
        if path in own or path.startswith('tools/test_'):
            continue
        if not path.endswith(('.md', '.json', '.py', '.jsonl', '.csv', '.txt')):
            continue
        for blob in meta.split()[2:4]:
            if not blob.strip('0') or blob in versions.get(path, []):
                continue
            data = _git(root, 'cat-file', 'blob', blob).decode()
            include(data)
            versions.setdefault(path, []).append(blob)
    if seeds.intersection(SEEDS) or selectors.intersection(SELECTORS):
        raise RuntimeError('ordered256 assignment conflicts in ledger, history or live register')
    return {'study_id': STUDY_ID, 'revision': target, 'ledger_revision': start,
            'source_sha256': sources, 'live_register_sha256': _sha(register),
            'historical_register_sha256': sources['external:' + LIVE_REGISTER],
            'intervening_assignment_sources': sorted(versions),
            'history_sha256': _sha(_canonical(versions)),
            'reserved_seed_count': len(seeds), 'reserved_selector_count': len(selectors),
            'reserved_seeds': sorted(seeds), 'reserved_selectors': sorted(map(list, selectors)),
            'candidate_seeds': list(SEEDS), 'candidate_selectors': [
                {'shard': shard, 'row_group': group} for shard, group in SELECTORS]}

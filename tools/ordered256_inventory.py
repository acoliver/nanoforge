"""Read-only committed-history provenance check for ordered256, called after claim."""
from __future__ import annotations

from collections import Counter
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


_RANGE = r'(?:\.\.|–|—|-|through|to)'
_ITEM = rf'\d+(?:\s*{_RANGE}\s*\d+)?'
_LIST = rf'{_ITEM}(?:\s*(?:,\s*(?:and\s+)?|/|and)\s*{_ITEM})*'
_LABEL = re.compile(r'\b(?:random\s+)?(seeds?|(?:row[ -]?)?groups?|selectors?|rg)\b', re.I)
_DECLARATION = re.compile(rf'\s*(?:[:=#]|is\b|are\b|of\b)?\s*(?:\[({_LIST})\]|\(({_LIST})\)|({_LIST}))', re.I)
_SHARD = re.compile(r'shard_\d{5}(?:\.parquet)?')


def _numbers(text):
    if not re.fullmatch(_LIST, text, re.I):
        raise RuntimeError('unresolved assignment list')
    result = set()
    for item in re.findall(_ITEM, text, re.I):
        ends = list(map(int, re.findall(r'\d+', item)))
        if not 0 <= ends[-1] - ends[0] <= 100000:
            raise RuntimeError('invalid assignment range')
        result.update(range(ends[0], ends[-1] + 1))
    return result


def _reservations(text: str, *, strict: bool = False):
    seeds, selectors = set(), set()

    def reserve(seed, ids, shard):
        if seed:
            seeds.update(ids)
        else:
            if not isinstance(shard, str) or not _SHARD.fullmatch(shard):
                raise RuntimeError('unresolved assignment shard')
            selectors.update((shard.removesuffix('.parquet') + '.parquet', n) for n in ids)

    def prose(value):
        for line in value.splitlines():
            shards = set(_SHARD.findall(line))
            plain = line.replace('`', '').replace('_', ' ').replace(chr(34), '').replace(chr(39), '')
            labels = list(_LABEL.finditer(plain))
            for i, label in enumerate(labels):
                end = labels[i+1].start() if i+1 < len(labels) else len(plain)
                field = re.split(r'[;|]', plain[label.end():end], 1)[0]
                match = _DECLARATION.match(field)
                if not match:
                    # Unresolved declarations in an intervening assignment must
                    # stop the scan even in a document that also contains code.
                    if strict or re.match(r'\s*[:=#]?\s*(?:unknown|tbd|undecided|\?|…|\.\.\.)', field, re.I):
                        raise RuntimeError('unresolved register declaration')
                    continue
                tail = field[match.end():].strip()
                if (strict and tail not in ('', '.') and not
                        (i + 1 < len(labels) and tail in (',', 'and', ', and'))):
                    raise RuntimeError('partially resolved register declaration')
                ids = _numbers(next(group for group in match.groups() if group))
                seed = label[1].lower().startswith('seed')
                if not seed and strict and (len(shards) > 1 or ('shard' in plain.lower() and not shards)):
                    raise RuntimeError('ambiguous register shard')
                for shard in shards or {'shard_00001'}:
                    reserve(seed, ids, shard)

    def structured(value, shard='shard_00001', kind=None):
        if isinstance(value, list):
            if strict and kind and not value:
                raise RuntimeError('empty assignment list')
            for entry in value:
                structured(entry, shard, kind)
        elif isinstance(value, dict):
            shard = value.get('shard', shard)
            if kind and strict and not any('group' in k.lower() for k in value):
                raise RuntimeError('incomplete assignment object')
            for key, entry in value.items():
                name = re.sub('[^a-z]', '', key.lower())
                if name.endswith(('seed', 'seeds')):
                    structured(entry, shard, 'seed')
                elif name.endswith(('rowgroup', 'rowgroups', 'selector', 'selectors')) or name in ('groups', 'group', 'rg'):
                    structured(entry, shard, 'group')
                elif strict and re.search(r'seed|selector|rowgroup', name):
                    raise RuntimeError('unknown structured assignment field')
                else:
                    structured(entry, shard)
        elif kind and (type(value) is int or isinstance(value, str)):
            if not strict and isinstance(value, str) and not re.fullmatch(_LIST, value, re.I):
                prose(value)
            else:
                reserve(kind == 'seed', _numbers(str(value)), shard)
        elif kind and strict:
            raise RuntimeError('invalid structured assignment')
        elif isinstance(value, str):
            prose(value)

    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise RuntimeError('duplicate assignment field')
        return fields

    if text.lstrip().startswith(('{', '[')):
        try:
            structured(json.loads(text, object_pairs_hook=unique_fields))
        except json.JSONDecodeError as error:
            if strict:
                raise RuntimeError('invalid register JSON') from error
            prose(text)
    else:
        prose(text)
    # Include direct RNG calls in test code and numeric literals in source tables.
    seeds.update(int(token) for token in re.findall(r'(?<![a-zA-Z0-9])\d{5}(?![a-zA-Z0-9])', text)
                 if int(token) in SEEDS)
    # A conflicting interval need not mention any candidate literal. Look for
    # candidates inside source ranges even outside a labelled field.
    for lo, hi in re.findall(rf'(?<!\w)(\d{{5}})\s*{_RANGE}\s*(\d{{5}})(?!\w)', text, re.I):
        seeds.update(seed for seed in SEEDS if int(lo) <= seed <= int(hi))
    for lo, hi in re.findall(r'\brange\(\s*(\d{5})\s*,\s*(\d{5})', text):
        seeds.update(seed for seed in SEEDS if int(lo) <= seed < int(hi))
    if strict and not (seeds or selectors):
        raise RuntimeError('register contains no identifiable reservations')
    return seeds, selectors


def _register_delta(historical, live):
    # The audited ledger covers unchanged lines. Reconcile every new line and
    # reject truncation rather than certifying a fragment containing one seed.
    previous = Counter(historical.decode().splitlines())
    current = Counter(live.decode().splitlines())
    parent = 'count-unigram-committed256'
    for line in previous - current:
        if line.strip() and parent not in line:
            raise RuntimeError('historical register entry removed')
    changes = [line for line in (current - previous).elements() if line.strip()]
    if not any(parent in line and re.search(r'retir|clos|inconclusive|spent|no retry', line, re.I)
               for line in changes):
        raise RuntimeError('parent closeout missing')
    seeds, selectors = set(), set()
    for line in changes:
        found, groups = _reservations(line, strict=True)
        seeds.update(found)
        selectors.update(groups)
    if not ({78101, 78102, 78103} <= seeds and
            all(('shard_00001.parquet', group) in selectors for group in (54, 55))):
        raise RuntimeError('incomplete parent closeout reservations')
    return seeds, selectors


def verify_inventory(root: Path, data_root: Path, revision: str) -> dict:
    """Only the durable claim holder can invoke this check. Bind both register versions."""
    start, target = _commit(root, LEDGER_REVISION), _commit(root, revision)
    _git(root, 'merge-base', '--is-ancestor', start, target)
    ledger, sources = _verify_ledger(root, data_root, target)
    seeds, selectors, _ = _assignments(ledger, 'historical')
    register = (data_root / LIVE_REGISTER).read_bytes()
    if not register.strip() or _sha(register) == sources['external:' + LIVE_REGISTER]:
        raise RuntimeError('missing post-closeout register')
    historical = (data_root / HISTORICAL_REGISTER).read_bytes()
    if _sha(historical) != sources['external:' + LIVE_REGISTER]:
        raise RuntimeError('historical register changed during review')
    try:
        live_seeds, live_selectors = _register_delta(historical, register)
    except (UnicodeDecodeError, RuntimeError) as error:
        raise RuntimeError('live register is ambiguous or incomplete') from error
    seeds.update(live_seeds)
    selectors.update(live_selectors)

    def include(text):
        more_seeds, more_selectors = _reservations(text)
        # Include split assignments in tables, multiline code, and qualified
        # labels even when another field separates the name from its value.
        for match in re.finditer(r'(?i)\b(?:row[ _-]?groups?|selectors?|rg)\b[^;\n]{0,90}'
                                 r'(?:\n\s*)?(?<![.\d])(6[01])(?![.\d])', text):
            if ('shard_00001.parquet', int(match[1])) not in more_selectors and not any(
                    group == int(match[1]) for _, group in more_selectors):
                raise RuntimeError('ambiguous historical selector reference')
        seeds.update(more_seeds)
        selectors.update(more_selectors)

    include(historical.decode())
    versions = {}
    # Look at each changed blob, including deleted reservations and merge resolutions.
    # The current study declares its own conditional inputs. They are not prior use.
    own = {f'plans/{STUDY_ID}.json', f'predictions/{STUDY_ID}/prior.json',
           f'predictions/{STUDY_ID}/forecast.json', 'tools/count_unigram_ordered256.py',
           'tools/ordered256_training.py', 'tools/ordered256_inventory.py',
           'tools/ordered256_census.py', 'tools/test_ordered256_inventory.py',
           'tools/test_ordered256_census.py'}
    changes = _git(root, 'log', '--no-renames', '-m', '--raw', '--no-abbrev',
                   '--format=', f'{start}..{target}').decode().splitlines()
    for change in changes:
        if not change.strip():
            continue
        meta, path = change.split('\t', 1)
        if path in own:
            continue
        for blob in meta.split()[2:4]:
            if not blob.strip('0') or blob in versions.get(path, []):
                continue
            data = _git(root, 'cat-file', 'blob', blob)
            if b'\x00' in data:
                raise RuntimeError('cannot reconcile binary history')
            include(data.decode())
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

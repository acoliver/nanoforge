#!/usr/bin/env python3
"""One-shot eligibility and Git-committed approval gate for committed256.

This module reads source data only when ``--eligibility-only`` is explicitly
run. It never initializes a model, trains, scores, or launches an experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

from count_unigram_committed256_split import filter_candidates, select_first
from model_bpb import validate_token_bytes

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
BASE = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift')
HOLDOUT = Path(os.environ.get('NANOFORGE_HOLDOUT_DIR', '/Volumes/ext3/nanoforge-cache/holdout'))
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


def _claim_attempt() -> None:
    """Exclusively claim the sole attempt before opening any eligibility input."""
    HOLDOUT.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(ATTEMPT, flags, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump({'study_id': 'count-unigram-committed256', 'claimed_unix': time.time(),
                   'head': _git('rev-parse', 'HEAD'), 'state': 'eligibility-started',
                   'measurement_claims': 1}, stream)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _inventory() -> tuple[set[int], set[int]]:
    if not REGISTER.is_file():
        raise RuntimeError('external experiment register is missing')
    own_assignment_records = {
        ROOT / 'plans/count-unigram-committed256.json',
        ROOT / 'predictions/count-unigram-committed256/prior.json',
        ROOT / 'predictions/count-unigram-committed256/forecast.json',
        ROOT / 'reports/count-unigram-committed256.md',
    }
    paths = [p for p in ROOT.rglob('*') if p.is_file() and p.suffix in {'.json', '.md', '.py'}
             and '.git' not in p.parts and p not in own_assignment_records
             and p not in {MANIFEST, APPROVAL, Path(__file__).resolve()}]
    content = '\n'.join(p.read_text(encoding='utf-8') for p in paths if _is_text(p))
    content += '\n' + REGISTER.read_text(encoding='utf-8')
    used_seeds = set()
    for seed_label in re.finditer(r'\bseeds?\b', content, re.I):
        line_end = content.find('\n', seed_label.end())
        if line_end < 0:
            line_end = len(content)
        references = content[seed_label.end():min(line_end, seed_label.end() + 120)]
        for first, last in re.findall(r'(?<![0-9])([0-9]{5})(?:[–-]([0-9]{5}))?(?![0-9])', references):
            low = int(first)
            used_seeds.add(low)
            if last:
                high = int(last)
                if low <= high and high - low <= 100:
                    used_seeds.update(range(low, high + 1))
    groups = set()
    source_matches = list(re.finditer(r'shard_00001[.]parquet', content, re.I))
    for index, source in enumerate(source_matches):
        end = source_matches[index + 1].start() if index + 1 < len(source_matches) else len(content)
        other_shard = re.search(r'shard_[0-9]{5}[.]parquet', content[source.end():end], re.I)
        if other_shard:
            end = source.end() + other_shard.start()
        section = content[source.end():min(end, source.end() + 180)]
        locator_pattern = r'row-group(?:s)?[ ]+([0-9]+)(?::([0-9]+)|[ ]+through[ ]+([0-9]+))?'
        for locator in re.finditer(locator_pattern, section, re.I):
            after = source.end() + locator.end()
            following = content[after:after + 100]
            if re.search(r'\bof[ ]+shard_[0-9]{5}[.]parquet', following, re.I):
                continue
            first = int(locator.group(1))
            stop = int(locator.group(2)) if locator.group(2) else int(locator.group(3)) + 1 if locator.group(3) else first + 1
            groups.update(range(first, stop))
    return used_seeds, groups


def _is_text(path: Path) -> bool:
    try:
        path.read_text(encoding='utf-8')
        return True
    except UnicodeDecodeError:
        return False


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
                   deadline: float | None = None):
    def encoded_rows():
        for text in rows:
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError('eligibility exceeded the frozen 7200-second duration limit')
            yield text, [int(token) for token in tokenizer.encode(text, num_threads=1)]

    census_text: set[str] = set()
    eligible = filter_candidates(encoded_rows(), excluded_text, excluded_tokens, census_text,
                                 selected_text, selected_tokens)
    return eligible, census_text


def _make_manifest(deadline: float) -> dict:
    used_seeds, used_groups = _inventory()
    reused_seeds = sorted(set(SEEDS) & used_seeds)
    reused_groups = sorted({TRAIN_GROUP, EVAL_GROUP} & used_groups)
    if reused_seeds or reused_groups:
        raise RuntimeError(f'candidate assignments are not fresh: seeds={reused_seeds}, groups={reused_groups}')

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
    for name, group, target in (('train', TRAIN_GROUP, TRAIN_COUNT), ('eval', EVAL_GROUP, EVAL_COUNT)):
        rows = _text_rows(current, group)
        eligible, _ = _eligible_rows(rows, tokenizer, historical_text, historical_tokens,
                                     selected_text, selected_tokens, deadline)
        selected = select_first(eligible, target, selected_text, selected_tokens)
        chosen[name] = [{'row_index': row[0], 'text_sha256': row[3],
                         'token_ids_65_sha256': row[4]} for row in selected]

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
        'inventory': {'used_seed_count': len(used_seeds), 'used_selector_count': len(used_groups),
                      'sha256': sha(canonical({'seeds': sorted(used_seeds), 'groups': sorted(used_groups)}))},
        'tokenizer': {'vocab_size': VOCAB, 'special_ids': sorted(token_special),
                      'token_bytes_sha256': fingerprints['token_bytes.pt']},
        'ordered_identities': chosen,
    }


def eligibility_preflight() -> dict:
    deadline = time.monotonic() + 7200
    _claim_attempt()
    manifest = _make_manifest(deadline)
    if time.monotonic() > deadline:
        raise RuntimeError('eligibility exceeded the frozen 7200-second duration limit')
    payload = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False).encode('utf-8') + b'\n'
    if MANIFEST.exists():
        raise RuntimeError('ordered identity manifest already exists; one-shot eligibility cannot overwrite it')
    MANIFEST.write_bytes(payload)
    return {'status': 'eligibility_complete', 'manifest_sha256': sha(payload),
            'train_documents': TRAIN_COUNT, 'eval_documents': EVAL_COUNT}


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
    """Require the independent review record to bind the exact manifest bytes."""
    if not isinstance(approval, dict) or approval.get('study_id') != 'count-unigram-committed256':
        raise RuntimeError('approval study identity mismatch')
    if approval.get('approved') is not True:
        raise RuntimeError('independent review has not approved the manifest')
    if not isinstance(approval.get('reviewer'), str) or not approval['reviewer'].strip():
        raise RuntimeError('approval reviewer identity is required')
    if approval.get('manifest_sha256') != sha(manifest_bytes):
        raise RuntimeError('approval does not bind the exact ordered manifest SHA256')
    if set(approval) != {'study_id', 'approved', 'reviewer', 'manifest_sha256'}:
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
    return manifest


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

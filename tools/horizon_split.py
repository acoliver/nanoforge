#!/usr/bin/env python3
"""Eligibility-only split verification for count-unigram-horizon256.

`load_signed_split()` verifies the externally stored Ed25519-signed manifest and
receipt on every call, rechecks all input fingerprints and row identities, then
returns CPU torch.long tensors shaped [512, 65], [256, 65], [32768]. It performs
no model construction, training, scoring, or BPB calculation. Set
NANOFORGE_HOLDOUT_DIR to the external holdout directory. The signed manifest,
receipt, and public key stay outside Git.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
BASE = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift')
PINNED = REPO / 'nanochat-pinned'
HOLDOUT = Path(os.environ.get('NANOFORGE_HOLDOUT_DIR', '/Volumes/ext3/nanoforge-cache/holdout'))
TOKENIZER_DIR = BASE / 'tokenizer'
VALIDATION_SHARD = BASE / 'base_data_climbmix/shard_06542.parquet'
TRAIN_SHARD = HOLDOUT / 'shard_00001.parquet'
MANIFEST = HOLDOUT / 'count-unigram-horizon256-signed-manifest.json'
RECEIPT = HOLDOUT / 'count-unigram-horizon256-receipt.json'
PUBLIC_KEY = HOLDOUT / 'count-unigram-horizon256-ed25519.pub'
PRIVATE_KEY = HOLDOUT / 'count-unigram-horizon256-ed25519.key'
OLD_TRAIN_SHARD = BASE / 'base_data_climbmix/shard_00000.parquet'
REGISTER = BASE / 'operations/experiment-register.md'

PIN = '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd'
SEEDS = (77901, 77902, 77903)
TRAIN_GROUP, HELDOUT_GROUP = 37, 42
TRAIN_COUNT, HELDOUT_COUNT, TOKEN_WIDTH, VOCAB_SIZE = 512, 256, 65, 32768
EXPECTED_FINGERPRINTS = {
    'gpt.py': '8cdedc2e418b9d4dc45884e07f59904fcdec066bb3d76664b2adf2d415f704e3',
    'optim.py': '7c9b714c6f76e3a9d50fc530044b2767d0cd89391237e609548f1cd730afed8f',
    'dataloader.py': '5cc72d7207931f112d685ba8e04c112e1a4ab7756dbbb29b95bdb4908a21864d',
    'tokenizer.py': 'e6f12cb88fead3e6d0d45a7dd2af4192280712d92bfde83e2399cc4b3a0860fb',
    'tokenizer.pkl': '600f65d38c0e5df0bc32e192d6936a84b8309a0f9fa5361d8849a0e059c986b9',
    'token_bytes.pt': '06cde32ebf11307d4265dfaa164e596597bdbc552c7845686ca81b29d8a89baf',
    'train_shard': 'd4cfe1de19f4fd976022a9047458655968bc5583582ec5fa714801ec2be2c93c',
    'validation_shard': '769fe59d108dfd2cfa186c63173b83fbfb90a7adb3519519ba6eaa6ca9889f94',
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def token_digest(tokens: Sequence[int]) -> str:
    return sha256_bytes(canonical_json(list(tokens[:TOKEN_WIDTH])))


def document_identity(text: str, tokens: Sequence[int]) -> tuple[str, str]:
    return sha256_bytes(text.encode('utf-8')), token_digest(tokens)


def unique_by_both(rows: Iterable[tuple[str, Sequence[int]]]) -> list[tuple[int, str, list[int], str, str]]:
    """Deduplicate by either exact UTF-8 text or first-65 token identity."""
    seen_text: set[str] = set()
    seen_tokens: set[str] = set()
    result = []
    for row_index, (text, tokens) in enumerate(rows):
        if not isinstance(text, str) or not text:
            raise ValueError(f'row {row_index}: text must be a nonempty string')
        ids = [int(token) for token in tokens[:TOKEN_WIDTH]]
        if len(ids) != TOKEN_WIDTH or any(token < 0 or token >= VOCAB_SIZE for token in ids):
            raise ValueError(f'row {row_index}: expected exactly {TOKEN_WIDTH} valid token IDs')
        text_hash, token_hash = document_identity(text, ids)
        duplicate = text_hash in seen_text or token_hash in seen_tokens
        seen_text.add(text_hash)
        seen_tokens.add(token_hash)
        if duplicate:
            continue
        result.append((row_index, text, ids, text_hash, token_hash))
    return result


def verify_ed25519(payload: bytes, signature_hex: str, public_key_hex: str) -> None:
    if len(bytes.fromhex(public_key_hex)) != 32 or len(bytes.fromhex(signature_hex)) != 64:
        raise RuntimeError('invalid Ed25519 key or signature length')
    public_der = bytes.fromhex('302a300506032b6570032100') + bytes.fromhex(public_key_hex)
    try:
        with tempfile.TemporaryDirectory(prefix='horizon-signature-') as scratch:
            directory = Path(scratch)
            key_path = directory / 'public.der'
            signature_path = directory / 'signature.bin'
            payload_path = directory / 'payload.bin'
            key_path.write_bytes(public_der)
            signature_path.write_bytes(bytes.fromhex(signature_hex))
            payload_path.write_bytes(payload)
            subprocess.run([
                'openssl', 'pkeyutl', '-verify', '-pubin', '-keyform', 'DER',
                '-inkey', str(key_path), '-rawin', '-in', str(payload_path),
                '-sigfile', str(signature_path),
            ], check=True, capture_output=True, text=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError('signed split manifest signature verification failed') from exc


def verify_fingerprints() -> dict[str, str]:
    if PINNED.resolve() != (REPO / 'nanochat-pinned').resolve():
        raise RuntimeError('pinned checkout path mismatch')
    import subprocess
    revision = subprocess.run(['git', '-C', str(PINNED), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    if revision != PIN:
        raise RuntimeError(f'pinned nanochat revision mismatch: {revision}')
    paths = {
        'gpt.py': PINNED / 'nanochat/gpt.py',
        'optim.py': PINNED / 'nanochat/optim.py',
        'dataloader.py': PINNED / 'nanochat/dataloader.py',
        'tokenizer.py': PINNED / 'nanochat/tokenizer.py',
        'tokenizer.pkl': TOKENIZER_DIR / 'tokenizer.pkl',
        'token_bytes.pt': TOKENIZER_DIR / 'token_bytes.pt',
        'train_shard': TRAIN_SHARD,
        'validation_shard': VALIDATION_SHARD,
    }
    actual = {name: sha256_file(path) for name, path in paths.items()}
    if actual != EXPECTED_FINGERPRINTS:
        raise RuntimeError(f'pinned input fingerprint mismatch: {actual}')
    return actual


def verify_manifest_and_receipt() -> tuple[dict, dict]:
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    receipt = json.loads(RECEIPT.read_text(encoding='utf-8'))
    public_key = PUBLIC_KEY.read_text(encoding='ascii').strip()
    signed = {key: value for key, value in manifest.items() if key != 'signature_ed25519'}
    verify_ed25519(canonical_json(signed), manifest['signature_ed25519'], public_key)
    receipt_payload = {key: value for key, value in receipt.items() if key != 'signature_ed25519'}
    verify_ed25519(canonical_json(receipt_payload), receipt['signature_ed25519'], public_key)
    if receipt_payload.get('public_key_sha256') != sha256_bytes(bytes.fromhex(public_key)):
        raise RuntimeError('receipt signing-key fingerprint mismatch')
    if receipt_payload.get('manifest_sha256') != sha256_bytes(canonical_json(signed)):
        raise RuntimeError('receipt does not bind the signed manifest')
    if manifest.get('study_id') != 'count-unigram-horizon256' or manifest.get('pinned_revision') != PIN:
        raise RuntimeError('manifest identity or pinned revision mismatch')
    return signed, receipt_payload


def _verify_controls(manifest: dict) -> None:
    if manifest.get('seeds') != list(SEEDS):
        raise RuntimeError('signed manifest seed list mismatch')
    if manifest.get('selectors') != {
        'train': {'shard': 'shard_00001.parquet', 'row_group': TRAIN_GROUP, 'documents': TRAIN_COUNT},
        'heldout': {'shard': 'shard_00001.parquet', 'row_group': HELDOUT_GROUP, 'documents': HELDOUT_COUNT},
    }:
        raise RuntimeError('signed manifest selector mismatch')
    if manifest.get('exclusion_census_complete') is not True:
        raise RuntimeError('signed manifest does not certify complete exclusion census')
    if manifest.get('eligibility_controls_passed') is not True:
        raise RuntimeError('signed manifest does not certify eligibility controls')


def load_signed_split() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and re-verify the signed, eligibility-only split.

    Returns CPU ``torch.long`` tensors: train ``[512, 65]``, heldout
    ``[256, 65]``, and pinned token-byte table ``[32768]``. The function
    validates the Ed25519 signatures, receipt binding, revision and file
    fingerprints, manifest controls, ordered row identities, and both text and
    token digests at use. It never initializes a model or computes a score.
    """
    manifest, receipt = verify_manifest_and_receipt()
    _verify_controls(manifest)
    fingerprints = verify_fingerprints()
    if manifest.get('fingerprints') != fingerprints or receipt.get('fingerprints') != fingerprints:
        raise RuntimeError('signed receipt fingerprints do not match local inputs')
    if manifest.get('census_fingerprints') != {
        'shard_00000.parquet': sha256_file(OLD_TRAIN_SHARD),
        'shard_06542.parquet': sha256_file(VALIDATION_SHARD),
    }:
        raise RuntimeError('signed exclusion-census shard fingerprint mismatch')
    try:
        import pyarrow.parquet as pq
        from nanochat.tokenizer import RustBPETokenizer
    except ImportError as exc:
        raise RuntimeError('pyarrow and the pinned nanochat tokenizer dependencies are required') from exc
    tokenizer = RustBPETokenizer.from_directory(str(TOKENIZER_DIR))
    token_bytes = torch.load(TOKENIZER_DIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    if tuple(token_bytes.shape) != (VOCAB_SIZE,) or token_bytes.device.type != 'cpu':
        raise RuntimeError('token-byte table must be a CPU vector with 32768 entries')
    if token_bytes.dtype not in (torch.int32, torch.int64) or (token_bytes < 0).any():
        raise RuntimeError('token-byte table must contain nonnegative integer values')
    token_bytes = token_bytes.to(dtype=torch.long)
    shards = {'shard_00001.parquet': pq.ParquetFile(TRAIN_SHARD)}
    train, heldout = [], []
    both_text: set[str] = set()
    both_tokens: set[str] = set()
    for split_name, destination, expected_count in (
        ('train', train, TRAIN_COUNT), ('heldout', heldout, HELDOUT_COUNT)
    ):
        selector = manifest['selectors'][split_name]
        parquet = shards['shard_00001.parquet']
        group, row_group = selector['row_group'], selector['row_group']
        if row_group >= parquet.num_row_groups or selector['shard'] != 'shard_00001.parquet':
            raise RuntimeError(f'{split_name}: invalid source selector')
        texts = parquet.read_row_group(group, columns=['text']).column('text').to_pylist()
        identities = manifest['ordered_identities'][split_name]
        if len(identities) != expected_count:
            raise RuntimeError(f'{split_name}: signed identity count mismatch')
        for expected in identities:
            row = expected['row_index']
            if row < 0 or row >= len(texts):
                raise RuntimeError(f'{split_name}: signed row index out of range')
            text = texts[row]
            encoded = tokenizer.encode(text, num_threads=1)
            ids = [int(value) for value in encoded[:TOKEN_WIDTH]]
            text_hash, ids_hash = document_identity(text, ids)
            if text_hash != expected['text_sha256'] or ids_hash != expected['token_ids_65_sha256']:
                raise RuntimeError(f'{split_name}: signed identity mismatch at ordered row {row}')
            if text_hash in both_text or ids_hash in both_tokens:
                raise RuntimeError('split contains an exact-text or token-ID overlap')
            both_text.add(text_hash)
            both_tokens.add(ids_hash)
            destination.append(ids)
    if tuple(map(len, train)) != (TOKEN_WIDTH,) * TRAIN_COUNT or tuple(map(len, heldout)) != (TOKEN_WIDTH,) * HELDOUT_COUNT:
        raise RuntimeError('signed split has invalid token lengths')
    train_tensor = torch.tensor(train, dtype=torch.long, device='cpu')
    heldout_tensor = torch.tensor(heldout, dtype=torch.long, device='cpu')
    expected_tensors = manifest.get('tensor_sha256', {})
    if expected_tensors != {
        'train': sha256_bytes(train_tensor.numpy().tobytes()),
        'heldout': sha256_bytes(heldout_tensor.numpy().tobytes()),
        'token_bytes': sha256_bytes(token_bytes.numpy().tobytes()),
    }:
        raise RuntimeError('signed tensor digest mismatch')
    return train_tensor, heldout_tensor, token_bytes


def _verify_signing_key() -> str:
    if not PRIVATE_KEY.is_file() or not PUBLIC_KEY.is_file():
        raise RuntimeError('pre-provisioned external Ed25519 signing key and public key are required')
    public_hex = PUBLIC_KEY.read_text(encoding='ascii').strip()
    if len(bytes.fromhex(public_hex)) != 32:
        raise RuntimeError('external Ed25519 public key must contain 32 bytes')
    derived_der = subprocess.run(
        ['openssl', 'pkey', '-in', str(PRIVATE_KEY), '-pubout', '-outform', 'DER'],
        check=True, capture_output=True,
    ).stdout
    if derived_der[-32:].hex() != public_hex:
        raise RuntimeError('external Ed25519 private/public key pair does not match')
    return public_hex


def _sign(payload: bytes) -> tuple[str, str]:
    public_hex = _verify_signing_key()
    with tempfile.TemporaryDirectory(prefix='horizon-sign-') as scratch:
        message = Path(scratch) / 'message.bin'
        signature = Path(scratch) / 'signature.bin'
        message.write_bytes(payload)
        subprocess.run([
            'openssl', 'pkeyutl', '-sign', '-inkey', str(PRIVATE_KEY), '-rawin',
            '-in', str(message), '-out', str(signature),
        ], check=True, capture_output=True, text=True)
        signature_hex = signature.read_bytes().hex()
    public_hex = PUBLIC_KEY.read_text(encoding='ascii').strip()
    verify_ed25519(payload, signature_hex, public_hex)
    return signature_hex, public_hex


def _registered_sources() -> tuple[set[int], set[tuple[str, int]]]:
    seed_text = []
    selector_text = []
    for path in ROOT.rglob('*'):
        if not path.is_file() or '.git' in path.parts or path.suffix not in {'.json', '.md', '.py'}:
            continue
        if path in {
            ROOT / 'plans/count-unigram-horizon256.json',
            ROOT / 'predictions/count-unigram-horizon256/prior.json',
            Path(__file__),
        }:
            continue
        try:
            text = path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        seed_text.append(text)
        selector_text.append(text)
    if not REGISTER.is_file():
        raise RuntimeError('external experiment register is missing')
    external = REGISTER.read_text(encoding='utf-8')
    seed_text.append(external)
    selector_text.append(external)
    used_seeds = set()
    for text in seed_text:
        used_seeds.update(int(value) for value in re.findall(r'(?<![0-9])([0-9]{5})(?![0-9])', text))
        for first, last in re.findall(r'(?<![0-9])([0-9]{5})[–-]([0-9]{5})(?![0-9])', text):
            low, high = int(first), int(last)
            if high >= low and high - low <= 100:
                used_seeds.update(range(low, high + 1))
    selectors = set()
    for text in selector_text:
        for match in re.finditer(r'shard_00001[.]parquet.{0,100}?row-group(?:s)?[ ]+([0-9]+)(?::([0-9]+)|[ ]+through[ ]+([0-9]+))?', text, re.I | re.S):
            first = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else int(match.group(3)) + 1 if match.group(3) else first + 1
            selectors.update(('shard_00001.parquet', group) for group in range(first, end))
    return used_seeds, selectors


def _load_rows(parquet, group: int) -> list[str]:
    return parquet.read_row_group(group, columns=['text']).column('text').to_pylist()


def _hash_census(texts: Iterable[str], tokenizer) -> tuple[set[str], set[str], int]:
    text_hashes, token_hashes, rows = set(), set(), 0
    for text in texts:
        if not isinstance(text, str) or not text:
            raise RuntimeError('invalid empty/non-text document in exclusion census')
        ids = tokenizer.encode(text, num_threads=1)
        text_hashes.add(sha256_bytes(text.encode('utf-8')))
        token_hashes.add(token_digest(ids))
        rows += 1
    return text_hashes, token_hashes, rows


def eligibility_preflight() -> dict:
    """Run the single CPU-only selector/exclusion census and sign its result."""
    if MANIFEST.exists() or RECEIPT.exists():
        raise RuntimeError('eligibility artifacts already exist; this one-shot stage cannot be repeated')
    _verify_signing_key()
    used_seeds, used_selectors = _registered_sources()
    reused_seeds = sorted(set(SEEDS) & used_seeds)
    reused_groups = sorted(set((TRAIN_GROUP, HELDOUT_GROUP)) &
                           {group for shard, group in used_selectors if shard == 'shard_00001.parquet'})
    if reused_seeds or reused_groups:
        raise RuntimeError(f'reused seed or selector: seeds={reused_seeds}, groups={reused_groups}')
    fingerprints = verify_fingerprints()
    try:
        import sys
        import pyarrow.parquet as pq
        sys.path.insert(0, str(PINNED))
        from nanochat.tokenizer import RustBPETokenizer
    except ImportError as exc:
        raise RuntimeError('pyarrow and pinned tokenizer dependencies are required') from exc
    tokenizer = RustBPETokenizer.from_directory(str(TOKENIZER_DIR))
    old_train = pq.ParquetFile(OLD_TRAIN_SHARD)
    old_validation = pq.ParquetFile(VALIDATION_SHARD)
    current = pq.ParquetFile(TRAIN_SHARD)
    census_text, census_tokens = set(), set()
    census_counts = {}
    for name, parquet, groups in (
        ('shard_00000.parquet', old_train, range(old_train.num_row_groups)),
        ('shard_06542.parquet', old_validation, range(old_validation.num_row_groups)),
        ('shard_00001.parquet', current, (g for g in range(current.num_row_groups)
                                          if g not in {TRAIN_GROUP, HELDOUT_GROUP})),
    ):
        count = 0
        source_text, source_tokens = set(), set()
        groups_read = 0
        for group in groups:
            texts, tokens, rows = _hash_census(_load_rows(parquet, group), tokenizer)
            source_text.update(texts)
            source_tokens.update(tokens)
            count += rows
            groups_read += 1
        census_text.update(source_text)
        census_tokens.update(source_tokens)
        census_counts[name] = {
            'row_groups_in_shard': parquet.num_row_groups,
            'row_groups_censused': groups_read,
            'rows': count,
            'text_identity_sha256': sha256_bytes(canonical_json(sorted(source_text))),
            'token_identity_sha256': sha256_bytes(canonical_json(sorted(source_tokens))),
        }
    candidate_rows = {}
    chosen = {}
    selected_text: set[str] = set()
    selected_tokens: set[str] = set()
    for split_name, group, target in (('train', TRAIN_GROUP, TRAIN_COUNT),
                                      ('heldout', HELDOUT_GROUP, HELDOUT_COUNT)):
        selected = []
        for row_index, text in enumerate(_load_rows(current, group)):
            if not isinstance(text, str) or not text:
                raise RuntimeError(f'{split_name}: invalid text at row {row_index}')
            ids = tokenizer.encode(text, num_threads=1)
            if len(ids) < TOKEN_WIDTH:
                continue
            ids = [int(value) for value in ids[:TOKEN_WIDTH]]
            text_hash, ids_hash = document_identity(text, ids)
            if text_hash in census_text or ids_hash in census_tokens:
                continue
            if text_hash in selected_text or ids_hash in selected_tokens:
                continue
            selected_text.add(text_hash)
            selected_tokens.add(ids_hash)
            selected.append({'row_index': row_index, 'text_sha256': text_hash,
                             'token_ids_65_sha256': ids_hash})
            candidate_rows[(split_name, row_index)] = ids
            if len(selected) == target:
                break
        if len(selected) != target:
            raise RuntimeError(f'{split_name}: needed {target} eligible rows, found {len(selected)}')
        chosen[split_name] = selected
    train_text = {x['text_sha256'] for x in chosen['train']}
    train_ids = {x['token_ids_65_sha256'] for x in chosen['train']}
    if train_text & {x['text_sha256'] for x in chosen['heldout']} or train_ids & {x['token_ids_65_sha256'] for x in chosen['heldout']}:
        raise RuntimeError('train/heldout exact-text or first-65-token overlap')
    train_tokens = [candidate_rows[('train', row['row_index'])] for row in chosen['train']]
    heldout_tokens = [candidate_rows[('heldout', row['row_index'])] for row in chosen['heldout']]
    token_bytes = torch.load(TOKENIZER_DIR / 'token_bytes.pt', map_location='cpu', weights_only=True)
    if tuple(token_bytes.shape) != (VOCAB_SIZE,) or token_bytes.device.type != 'cpu':
        raise RuntimeError('pinned token-byte table shape/device mismatch')
    if token_bytes.dtype not in (torch.int32, torch.int64) or (token_bytes < 0).any():
        raise RuntimeError('pinned token-byte table values are invalid')
    token_bytes = token_bytes.to(dtype=torch.long)
    train_tensor = torch.tensor(train_tokens, dtype=torch.long, device='cpu')
    heldout_tensor = torch.tensor(heldout_tokens, dtype=torch.long, device='cpu')
    manifest = {
        'study_id': 'count-unigram-horizon256', 'pinned_revision': PIN,
        'seeds': list(SEEDS),
        'selectors': {
            'train': {'shard': 'shard_00001.parquet', 'row_group': TRAIN_GROUP, 'documents': TRAIN_COUNT},
            'heldout': {'shard': 'shard_00001.parquet', 'row_group': HELDOUT_GROUP, 'documents': HELDOUT_COUNT},
        },
        'fingerprints': fingerprints,
        'census_fingerprints': {
            'shard_00000.parquet': sha256_file(OLD_TRAIN_SHARD),
            'shard_06542.parquet': sha256_file(VALIDATION_SHARD),
        },
        'exclusion_census_complete': True, 'census': census_counts,
        'prior_selector_inventory_sha256': sha256_bytes(canonical_json(sorted(used_selectors))),
        'prior_seed_inventory_sha256': sha256_bytes(canonical_json(sorted(used_seeds))),
        'eligibility_controls_passed': True,
        'ordered_identities': chosen,
        'tensor_sha256': {
            'train': sha256_bytes(train_tensor.numpy().tobytes()),
            'heldout': sha256_bytes(heldout_tensor.numpy().tobytes()),
            'token_bytes': sha256_bytes(token_bytes.numpy().tobytes()),
        },
    }
    signature, public_hex = _sign(canonical_json(manifest))
    signed_manifest = dict(manifest, signature_ed25519=signature)
    MANIFEST.write_text(json.dumps(signed_manifest, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    receipt_payload = {
        'study_id': manifest['study_id'], 'manifest_sha256': sha256_bytes(canonical_json(manifest)),
        'fingerprints': fingerprints, 'census': census_counts,
        'ordered_train_digest': manifest['tensor_sha256']['train'],
        'ordered_heldout_digest': manifest['tensor_sha256']['heldout'],
        'public_key_sha256': sha256_bytes(bytes.fromhex(public_hex)),
    }
    receipt_signature, _ = _sign(canonical_json(receipt_payload))
    receipt = dict(receipt_payload, signature_ed25519=receipt_signature)
    RECEIPT.write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return {'status': 'eligibility_complete', 'fingerprints': fingerprints,
            'census': census_counts, 'train_documents': TRAIN_COUNT,
            'heldout_documents': HELDOUT_COUNT,
            'train_digest': manifest['tensor_sha256']['train'],
            'heldout_digest': manifest['tensor_sha256']['heldout'],
            'manifest_sha256': receipt_payload['manifest_sha256']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--eligibility-only', action='store_true')
    args = parser.parse_args()
    if not args.eligibility_only:
        parser.error('only --eligibility-only is supported; this tool never trains or scores')
    print(json.dumps(eligibility_preflight(), sort_keys=True))

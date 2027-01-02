"""Fail-closed orchestration for the ordered256 prospective study.

The command-line entry point does not access protected study inputs. The
protocol function is dependency-injected for disposable synthetic tests only;
production callbacks are intentionally not wired in this milestone.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, TypeVar

import eligibility_runner

STUDY_ID = 'count-unigram-ordered256'
TOTAL_SECONDS = 7200
Inventory = TypeVar('Inventory')


@dataclass(frozen=True)
class InventoryReadiness(Generic[Inventory]):
    provenance_complete: bool
    readiness_complete: bool
    inventory: Inventory


def _persist_manifest(path: Path, manifest: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as output:
        output.write(manifest)
        output.flush()
        os.fsync(output.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return hashlib.sha256(manifest).hexdigest()


def _validate_approval(approval: bytes, study_id: str, manifest_sha256: str) -> None:
    try:
        record = json.loads(approval)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('independent approval is not valid JSON') from error
    required = {'study_id', 'approved', 'independent', 'reviewer', 'author',
                'manifest_sha256'}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError('independent approval has an unexpected schema')
    if (record['study_id'] != study_id
            or record['approved'] is not True or record['independent'] is not True
            or not isinstance(record['reviewer'], str) or not record['reviewer'].strip()
            or not isinstance(record['author'], str) or not record['author'].strip()
            or record['reviewer'] == record['author']
            or record['manifest_sha256'] != manifest_sha256):
        raise ValueError('independent approval does not bind this study, revision and manifest')


def run_protocol(
    attempt_path: Path,
    manifest_path: Path,
    study_id: str,
    revision: str,
    required_environment: tuple[str, ...],
    inventory: Callable[[], Inventory],
    select: Callable[[Inventory], bytes],
    read_second_census: Callable[[], bytes],
    read_approval: Callable[[], tuple[bytes, bool]],
    train: Callable[[bytes, float], object],
    *,
    started_at: float | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> object:
    """Claim, prepare and independently approve one exact manifest before training."""
    if not study_id or not revision:
        raise ValueError('study ID and revision are required for durable claim binding')
    started = monotonic() if started_at is None else started_at

    def checked_inventory() -> InventoryReadiness[Inventory]:
        result = inventory()
        if (not isinstance(result, InventoryReadiness)
                or result.provenance_complete is not True
                or result.readiness_complete is not True):
            raise RuntimeError('complete provenance and readiness are required before selection')
        return result

    def select_and_persist(checked: InventoryReadiness[Inventory]) -> bytes:
        manifest = select(checked.inventory)
        if not isinstance(manifest, bytes) or not manifest:
            raise ValueError('ordered manifest must be nonempty bytes')
        _persist_manifest(manifest_path, manifest)
        return manifest

    manifest = eligibility_runner.run_once(
        attempt_path,
        required_environment,
        checked_inventory,
        select_and_persist,
        {'study_id': study_id, 'revision': revision},
    )
    manifest_sha256 = hashlib.sha256(manifest).hexdigest()
    if read_second_census() != manifest:
        raise ValueError('second census differs from the retained ordered manifest')
    approval, committed = read_approval()
    if committed is not True:
        raise ValueError('independent approval must be committed before training')
    _validate_approval(approval, study_id, manifest_sha256)
    remaining = TOTAL_SECONDS - (monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('shared 7200-second study budget expired before training')
    return train(manifest, remaining)


def main() -> int:
    print('blocked: real provenance and readiness callbacks are not available; no protected inputs were read')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())

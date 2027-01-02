"""Reusable one-shot eligibility ordering for local studies.

The runner validates only named environment variables before creating its
exclusive attempt record. Inventory and selection callbacks run only after the
record has been flushed to disk.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, TypeVar

Inventory = TypeVar('Inventory')
Selection = TypeVar('Selection')


def run_once(
    attempt_path: Path,
    required_environment: tuple[str, ...],
    inventory: Callable[[], Inventory],
    select: Callable[[Inventory], Selection],
    claim_context: dict[str, str] | None = None,
) -> Selection:
    """Claim one durable attempt, then inventory inputs and select in order.

    A successful claim is permanent, including when inventory or selection
    later fails. A competing process fails at exclusive creation without
    invoking either protected callback.
    """
    for name in required_environment:
        if not os.environ.get(name):
            raise RuntimeError(f'required environment variable is missing: {name}')

    context = claim_context or {}
    if (any(not isinstance(key, str) or not isinstance(value, str) or not value
            for key, value in context.items()) or {'claimed_unix', 'state'} & context.keys()):
        raise ValueError('claim context must contain nonempty string fields without reserved keys')
    attempt_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(attempt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    payload = (json.dumps({'claimed_unix': time.time(), 'state': 'eligibility-started',
                           **context},
                          sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    with os.fdopen(descriptor, 'wb') as record:
        record.write(payload)
        record.flush()
        os.fsync(record.fileno())
    directory = os.open(attempt_path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

    inventory_result = inventory()
    return select(inventory_result)

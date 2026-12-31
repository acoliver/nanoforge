"""Bounded CPU conformance screen for staged AdamW row replay."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PINNED = Path('/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned')
VENV_PYTHON = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/venv/bin/python')
CACHE = Path('/Volumes/ext3/nanoforge-cache')


def worker():
    sys.path.insert(0, str(PINNED))
    import torch
    from nanochat.optim import adamw_step_fused

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tolerance = 2e-6
    records = []

    def apply(state, gradient, schedule, step):
        weight, moment, variance = state
        lr, wd, beta1, beta2, eps = schedule
        adamw_step_fused(
            weight, gradient, moment, variance,
            torch.tensor(float(step)), torch.tensor(lr), torch.tensor(beta1),
            torch.tensor(beta2), torch.tensor(eps), torch.tensor(wd),
        )

    schedules = [
        (0.03, 0.00, 0.80, 0.90, 1e-6),
        (0.02, 0.04, 0.85, 0.92, 1e-6),
        (0.01, 0.07, 0.90, 0.95, 2e-6),
        (0.025, 0.02, 0.82, 0.93, 1e-6),
    ]
    for seed, width in ((1729, 1), (2718, 7)):
        generator = torch.Generator(device='cpu').manual_seed(seed)
        initial = (
            torch.rand(width, generator=generator) + 0.4,
            torch.rand(width, generator=generator) * 0.3 + 0.05,
            torch.rand(width, generator=generator) * 0.2 + 0.03,
        )
        initial = tuple(t.to(torch.float32).contiguous() for t in initial)
        grad0 = torch.rand(width, generator=generator).to(torch.float32) * 0.2
        grad_reactivate = torch.rand(width, generator=generator).to(torch.float32) * 0.4 + 0.1

        dense = tuple(x.clone() for x in initial)
        apply(dense, grad0, schedules[0], 1)
        for step, schedule in enumerate(schedules[1:3], start=2):
            apply(dense, torch.zeros_like(dense[0]), schedule, step)
        dense = tuple(x.clone() for x in dense)
        apply(dense, grad_reactivate, schedules[3], 4)

        lazy_base = tuple(x.clone() for x in initial)
        apply(lazy_base, grad0, schedules[0], 1)
        pending = schedules[1:3]
        lazy = tuple(x.clone() for x in lazy_base)
        for step, schedule in enumerate(pending, start=2):
            apply(lazy, torch.zeros_like(lazy[0]), schedule, step)
        apply(lazy, grad_reactivate, schedules[3], 4)

        naive = tuple(x.clone() for x in lazy_base)
        apply(naive, grad_reactivate, schedules[3], 4)
        errors = [float((a - b).abs().max()) for a, b in zip(dense, lazy)]
        bad_errors = [float((a - b).abs().max()) for a, b in zip(dense, naive)]
        if max(errors) > tolerance or max(bad_errors) <= tolerance:
            return {'status': 'ok', 'controls_valid': False, 'measurement':
                    {'metric': 'max_correct_replay_state_error', 'value': max(errors), 'unit': 'FP32'}}
        records.append({
            'seed': seed, 'width': width,
            'correct_max_abs': max(errors), 'correct_by_state': errors,
            'naive_skip_max_abs': max(bad_errors), 'naive_by_state': bad_errors,
            'dense_clock': 4, 'lazy_clock': 4, 'naive_clock': 4,
            'schedule_count': len(schedules),
        })

    # A repeated input ID must gather the same row twice. Output-head updates
    # are represented by a separate always-active state and never staged.
    table = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    ids = torch.tensor([1, 1, 0])
    gather_ok = torch.equal(table[ids], torch.tensor([[3.0, 4.0], [3.0, 4.0], [1.0, 2.0]]))
    output = (torch.tensor([0.7]), torch.tensor([0.2]), torch.tensor([0.1]))
    output_before = output[0].clone()
    for step, schedule in enumerate(schedules, start=1):
        apply(output, torch.tensor([0.3]), schedule, step)
    output_dense = not torch.equal(output[0], output_before)
    controls = gather_ok and output_dense and all(r['correct_max_abs'] <= tolerance for r in records)
    return {
        'status': 'ok', 'controls_valid': controls,
        'measurement': {'metric': 'max_correct_replay_state_error',
                        'value': max(r['correct_max_abs'] for r in records), 'unit': 'FP32'},
        'cases': records, 'gather_duplicate_ids': gather_ok,
        'output_head_dense_update': output_dense, 'tolerance': tolerance,
    }


def main():
    if '--worker' in sys.argv:
        print(json.dumps(worker(), separators=(',', ':')))
        return
    env = os.environ.copy()
    env.update({
        'TMPDIR': str(CACHE / 'tmp'), 'TMP': str(CACHE / 'tmp'), 'TEMP': str(CACHE / 'tmp'),
        'XDG_CACHE_HOME': str(CACHE / 'xdg'),
        'TORCHINDUCTOR_CACHE_DIR': str(CACHE / 'torchinductor'),
    })
    proc = subprocess.run([str(VENV_PYTHON), str(Path(__file__).resolve()), '--worker'],
                          cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if proc.returncode:
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(proc.returncode)
    print(proc.stdout.strip())


if __name__ == '__main__':
    main()

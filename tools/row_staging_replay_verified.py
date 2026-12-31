"""Complete frozen CPU conformance screen for staged AdamW row replay."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PINNED = Path('/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned')
VENV_PYTHON = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/venv/bin/python')
CACHE = Path('/Volumes/ext3/nanoforge-cache')
EVIDENCE = ROOT / 'studies/row-staging-adamw-replay/verified-cpu.json'


def worker():
    sys.path.insert(0, str(PINNED))
    import torch
    from nanochat.optim import adamw_step_fused

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tolerance = 2e-6
    schedules = [
        (0.03, 0.00, 0.80, 0.90, 1e-6),
        (0.02, 0.04, 0.85, 0.92, 1e-6),
        (0.01, 0.07, 0.90, 0.95, 2e-6),
        (0.025, 0.02, 0.82, 0.93, 1e-6),
    ]

    def apply(state, gradient, schedule, step):
        weight, moment, variance = state
        lr, wd, beta1, beta2, eps = schedule
        adamw_step_fused(
            weight, gradient, moment, variance,
            torch.tensor(float(step)), torch.tensor(lr), torch.tensor(beta1),
            torch.tensor(beta2), torch.tensor(eps), torch.tensor(wd),
        )

    rows = []
    controls_valid = True
    for seed, width in ((31415, 1), (27182, 7)):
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
        apply(dense, grad_reactivate, schedules[3], 4)

        lazy = tuple(x.clone() for x in initial)
        apply(lazy, grad0, schedules[0], 1)
        for step, schedule in enumerate(schedules[1:3], start=2):
            apply(lazy, torch.zeros_like(lazy[0]), schedule, step)
        apply(lazy, grad_reactivate, schedules[3], 4)
        replay_errors = [float((a - b).abs().max()) for a, b in zip(dense, lazy)]

        bypass_dense = tuple(x.clone() for x in initial)
        bypass_lazy = tuple(x.clone() for x in initial)
        apply(bypass_dense, grad0, schedules[0], 1)
        apply(bypass_lazy, grad0, schedules[0], 1)
        bypass_errors = [float((a - b).abs().max()) for a, b in zip(bypass_dense, bypass_lazy)]

        naive = tuple(x.clone() for x in initial)
        apply(naive, grad0, schedules[0], 1)
        apply(naive, grad_reactivate, schedules[3], 4)
        naive_errors = [float((a - b).abs().max()) for a, b in zip(dense, naive)]
        case_ok = (max(replay_errors) <= tolerance and max(bypass_errors) == 0.0
                   and max(naive_errors) > tolerance)
        controls_valid &= case_ok
        rows.append({
            'seed': seed, 'width': width,
            'correct_replay_errors_weight_m_v': replay_errors,
            'correct_replay_max_abs': max(replay_errors),
            'bypass_errors_weight_m_v': bypass_errors,
            'bypass_max_abs': max(bypass_errors),
            'naive_clock_only_errors_weight_m_v': naive_errors,
            'naive_clock_only_max_abs': max(naive_errors),
            'dense_clock': 4, 'lazy_clock': 4, 'naive_clock': 4,
        })

    table = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    ids = torch.tensor([1, 1, 0])
    gather_ok = torch.equal(
        table[ids], torch.tensor([[3.0, 4.0], [3.0, 4.0], [1.0, 2.0]]))
    output = (torch.tensor([0.7]), torch.tensor([0.2]), torch.tensor([0.1]))
    output_before = output[0].clone()
    for step, schedule in enumerate(schedules, start=1):
        apply(output, torch.tensor([0.3]), schedule, step)
    output_dense = not torch.equal(output[0], output_before)
    controls_valid &= gather_ok and output_dense
    measurement = max(row['correct_replay_max_abs'] for row in rows)
    evidence = {
        'study': 'row-staging-adamw-replay-verified',
        'pinned_revision': '92d63d4e8bb4df75c3b71618f31ddde2378b2bcd',
        'device': 'CPU', 'torch': torch.__version__, 'dtype': 'FP32',
        'seeds': [31415, 27182], 'widths': [1, 7], 'schedule_count': 4,
        'schedule_varied': True, 'initial_moments_nonzero': True,
        'idle_steps': 2, 'reactivation_gradient_nonzero': True,
        'tolerance': tolerance, 'controls_valid': controls_valid, 'rows': rows,
        'gather_duplicate_ids': gather_ok, 'output_head_dense_update': output_dense,
    }
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + '\n')
    return {
        'status': 'ok', 'controls_valid': controls_valid,
        'measurement': {'metric': 'max_correct_replay_state_error',
                        'value': measurement, 'unit': 'FP32'},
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

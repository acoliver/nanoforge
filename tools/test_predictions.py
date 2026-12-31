"""Exercise prospective scorecards through forge.py in disposable Git repositories."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

source = Path(__file__).resolve().parents[1]
temp_root = Path('/Volumes/ext3/nanoforge-cache')
temp_root.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
    root = Path(tmp)
    shutil.copy(source / 'forge.py', root)
    shutil.copy(source / 'nanoforge_predictions.py', root)
    (root / 'studies').mkdir()
    (root / 'audits').mkdir()
    (root / 'audits/queue-handoffs.json').write_text('{}\n')
    (root / 'studies/index.json').write_text(json.dumps([{
        'id': 'historical', 'state': 'stop', 'claim': 'Earlier finding',
        'finding': 'Recorded before this scorecard.', 'limits': 'One regime.',
        'next': 'No change.', 'evidence': ['studies/history.lean#oldFinding']
    }]))
    (root / 'studies/history.lean').write_text('theorem oldFinding : 1 = 1 := rfl\n')
    (root / 'predictions').mkdir()
    archive = root / 'archive/predictions'
    archive.mkdir(parents=True)
    archive.joinpath('optimizer-sensitivity-attempts.json').write_text(json.dumps([]))
    (root / 'studies/README.md').write_text('')
    (root / '.gitignore').write_text('')
    def run(*args, fail=None):
        result = sp.run(args, cwd=root, text=True, capture_output=True, env=dict(os.environ, TMPDIR=str(temp_root)))
        if fail is None and result.returncode:
            raise RuntimeError((args, result.stdout, result.stderr))
        if fail is not None and (result.returncode == 0 or fail not in result.stderr):
            raise RuntimeError((args, result.stdout, result.stderr, fail))
        return result.stdout + result.stderr
    run('git', 'init', '-q')
    run('git', 'config', 'user.name', 'Test')
    run('git', 'config', 'user.email', 'test@example.invalid')
    run(sys.executable, 'forge.py', 'render')
    run('git', 'add', '.')
    run('git', 'commit', '-qm', 'historical register fixture')
    assert 'historical' in run(sys.executable, 'forge.py', 'list')
    base_commit = run('git', 'rev-parse', 'HEAD').strip()
    archive.joinpath('optimizer-sensitivity-attempts.json').write_text(json.dumps([{
        'id': 'invalid-attempt', 'status': 'inconclusive', 'reason': 'No measurement ran.',
        'prior_commit': base_commit, 'forecast_commit': base_commit,
        'plan_commit': base_commit, 'evidence': 'studies/history.lean'
    }]))
    run('git', 'add', '.')
    run('git', 'commit', '-qm', 'archive an inconclusive attempt')

    def commit(message):
        run('git', 'add', '.')
        run('git', 'commit', '-qm', message)

    def study(key, prior_value, forecast_value, side, threshold, actual, control=True, decision='advance'):
        run(sys.executable, 'forge.py', 'prior', key)
        prior_path = root / 'predictions' / key / 'prior.json'
        prior = json.loads(prior_path.read_text())
        prior.update(empirical_prior='Matched baseline from the previous run.', prior_value=prior_value,
                     metric='held-out BPB', threshold=threshold, expected_side=side,
                     control='Dense unchanged control must pass.')
        prior_path.write_text(json.dumps(prior, indent=2) + '\n')
        commit(key + ' prior')
        prior_commit = run('git', 'log', '-1', '--format=%H', 'HEAD', '--', str(prior_path.relative_to(root))).strip()
        (root / 'unrelated-operator-note').write_text(key + ' unrelated stage note\n')
        commit(key + ' unrelated commit')
        run(sys.executable, 'forge.py', 'forecast', key)
        forecast_path = prior_path.parent / 'forecast.json'
        forecast = json.loads(forecast_path.read_text())
        assert forecast['prior_commit'] == prior_commit
        lean_path = root / 'studies/history.lean'
        forecast.update(forecast_value=forecast_value, measurement='Paired 3-seed BPB after 20 updates.',
                        lean='studies/history.lean#oldFinding',
                        lean_sha256=hashlib.sha256(lean_path.read_bytes()).hexdigest(),
                        scope='CPU fixture only', assumptions='Same data split and model size.')
        forecast_path.write_text(json.dumps(forecast, indent=2) + '\n')
        commit(key + ' forecast')
        run(sys.executable, 'forge.py', 'adjudicate', key)
        result_path = prior_path.parent / 'result.json'
        result = json.loads(result_path.read_text())
        evidence_path = root / 'studies' / (key + '-evidence.json')
        evidence_path.write_text(json.dumps({'runs': 3, 'metric': actual}) + '\n')
        result.update(research_decision=decision, control_valid=control,
                      observation='Three paired runs; one compact aggregate in evidence.', value=actual,
                      evidence=str(evidence_path.relative_to(root)),
                      evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest())
        result_path.write_text(json.dumps(result, indent=2) + '\n')
        commit(key + ' result and evidence')
        return evidence_path

    study('positive-hit', 4, 6, 'above', 5, 7, decision='stop')
    study('negative-hit', 6, 3, 'below', 5, 4)
    study('negative-miss', 7, 4, 'below', 5, 6)
    study('failed-control', 4, 6, 'above', 5, 7, control=False)
    study('no-change', 5, 5, 'above', 4, 6)
    study('known-replay', 5, 6, 'above', 4, 7)
    study('reversal-above-to-below', 6, 4, 'above', 5, 3)
    study('reversal-below-to-above', 4, 6, 'below', 5, 3)
    study('spoiled-hit', 6, 4, 'above', 5, 7)
    study('corrected-miss', 6, 4, 'above', 5, 3)
    study('observed-equal', 4, 6, 'above', 5, 5)
    study('boundary-prior', 5, 6, 'above', 5, 7)
    exclusions = root / 'audits/predictive-exclusions.json'
    exclusions.parent.mkdir(parents=True, exist_ok=True)
    exclusions.write_text(json.dumps([{
        'id': 'known-replay', 'reason': 'seed and split evidence already known; descriptive replay only',
        'evidence': 'studies/known-replay-evidence.json', 'prior_commit': base_commit
    }], indent=2) + '\n')
    commit('exclude known replay from score')
    output = run(sys.executable, 'forge.py', 'score')
    assert 'positive-hit: hit; research=stop; before-error=3; after-error=1; no-change=false' in output
    assert 'negative-hit: hit' in output and 'negative-miss: miss' in output
    assert 'threshold=5 below; actual=4; prior-direction=miss; forecast-direction=hit' in output
    assert 'reversal-above-to-below: miss; research=advance' in output
    assert 'prior-direction=miss; forecast-direction=hit; reversal=true' in output
    assert 'reversal-below-to-above: hit; research=advance' in output
    assert 'prior-direction=hit; forecast-direction=miss; reversal=true' in output
    assert 'spoiled-hit: hit; research=advance' in output and 'prior-direction=hit; forecast-direction=hit' in output
    assert 'corrected-miss: miss; research=advance' in output and 'prior-direction=miss; forecast-direction=hit' in output
    assert 'observed-equal: miss; research=advance' in output and 'prior-direction=unscored; forecast-direction=unscored' in output
    assert 'boundary-prior: hit; research=advance' in output and 'prior-direction=unscored; forecast-direction=unscored; reversal=false' in output
    assert 'Directional changes: corrected misses=4; spoiled hits=3' in output
    assert 'failed-control: inconclusive; research=advance; numerical comparison suppressed because controls are invalid' in output
    assert 'failed-control:' not in output or 'before-error=' not in output.split('failed-control:', 1)[1].splitlines()[0]
    assert 'failed-control' in output and 'numeric status unavailable' in output
    assert 'no-change: hit; research=advance; before-error=1; after-error=1; no-change=true' in output
    assert 'known-replay: excluded from predictive credit; seed and split evidence already known; descriptive replay only' in output
    assert 'known-replay: hit' not in output
    assert 'Review due: 12 committed result IDs not yet reviewed:' in output
    assert 'Archived inconclusive attempts: 1 (excluded from score)' in output
    loop_output = run(sys.executable, 'forge.py', 'loop')
    assert 'NanoForge loop · read-only preflight' in loop_output
    assert 'forecast scorecard:' in loop_output and 'No experiment or external command was run.' in loop_output
    assert 'positive-hit: hit; research=stop' in loop_output
    assert 'known-replay: excluded from predictive credit; seed and split evidence already known; descriptive replay only' in loop_output
    archive_path = archive / 'optimizer-sensitivity-attempts.json'
    archive_data = json.loads(archive_path.read_text())
    archive_data[0]['status'] = 'miss'
    archive_path.write_text(json.dumps(archive_data))
    run(sys.executable, 'forge.py', 'score', fail='Invalid archived prediction attempt')
    archive_data[0]['status'] = 'inconclusive'
    archive_path.write_text(json.dumps(archive_data))

    run(sys.executable, 'forge.py', 'prior', 'pending')
    pending_path = root / 'predictions/pending/prior.json'
    pending = json.loads(pending_path.read_text())
    pending.update(empirical_prior='Comparable prior recorded.', prior_value=1, metric='BPB',
                   threshold=2, expected_side='below', control='Unchanged control passes.')
    pending_path.write_text(json.dumps(pending, indent=2) + '\n')
    commit('pending prior')
    assert 'pending: unobserved (prior recorded; forecast not frozen)' in run(sys.executable, 'forge.py', 'score')
    run(sys.executable, 'forge.py', 'forecast', 'pending')
    pending_forecast_path = root / 'predictions/pending/forecast.json'
    pending_forecast = json.loads(pending_forecast_path.read_text())
    lean_path = root / 'studies/history.lean'
    pending_forecast.update(forecast_value=1, measurement='One BPB check.',
                            lean='studies/history.lean#oldFinding',
                            lean_sha256=hashlib.sha256(lean_path.read_bytes()).hexdigest(),
                            scope='Fixture only', assumptions='Same split.')
    pending_forecast_path.write_text(json.dumps(pending_forecast, indent=2) + '\n')
    commit('pending forecast')
    assert 'pending: unobserved (forecast frozen; measurement pending)' in run(sys.executable, 'forge.py', 'score')

    reviewed_ids = sorted(path.parent.name for path in (root / 'predictions').glob('*/result.json'))
    ledger = root / 'audits/forecast-review-ledger.json'
    ledger.write_text(json.dumps({'reviews': [{'id': 'fixture-review', 'result_ids': reviewed_ids}]}, indent=2) + '\n')
    commit('acknowledge committed result IDs')
    acknowledged = run(sys.executable, 'forge.py', 'score')
    assert 'Review cadence: 0 unreviewed committed result IDs; next review due at 5.' in acknowledged
    for key in ('due-one', 'due-two', 'due-three', 'due-four', 'due-five'):
        study(key, 1, 4, 'above', 3, 4)
    due_output = run(sys.executable, 'forge.py', 'score')
    assert 'Review due: 5 committed result IDs not yet reviewed:' in due_output
    assert all(key in due_output for key in ('due-one', 'due-two', 'due-three', 'due-four', 'due-five'))

    study('missing-evidence', 1, 4, 'above', 3, 4)
    missing_result = root / 'predictions/missing-evidence/result.json'
    missing_obj = json.loads(missing_result.read_text())
    missing_obj.update(evidence='studies/not-present.json', evidence_sha256='0' * 64)
    missing_result.write_text(json.dumps(missing_obj, indent=2) + '\n')
    commit('missing evidence fixture')
    run(sys.executable, 'forge.py', 'score', fail='Missing local evidence')

    future = study('future-evidence', 1, 4, 'above', 3, 4)
    run('git', 'rm', '-q', str(future.relative_to(root)))
    run('git', 'commit', '-qm', 'remove evidence before result validation')
    future.write_text('{"runs": 4}\n')
    commit('evidence arrives after result')
    run(sys.executable, 'forge.py', 'score', fail='Evidence must be committed after forecast and before result')

    changed = study('changed-evidence', 1, 4, 'above', 3, 4)
    changed.write_text('{"runs": 99}\n')
    changed_result = root / 'predictions/changed-evidence/result.json'
    changed_obj = json.loads(changed_result.read_text())
    changed_obj['observation'] += ' Revised note.'
    changed_result.write_text(json.dumps(changed_obj, indent=2) + '\n')
    commit('rewrite evidence')
    run(sys.executable, 'forge.py', 'score', fail='Changed evidence')
    study('boundary-forecast', 4, 6, 'above', 5, 7)
    boundary_forecast_path = root / 'predictions/boundary-forecast/forecast.json'
    boundary_forecast = json.loads(boundary_forecast_path.read_text())
    boundary_forecast['forecast_value'] = 5
    boundary_forecast_path.write_text(json.dumps(boundary_forecast, indent=2) + '\n')
    commit('exact threshold forecast fixture')
    run(sys.executable, 'forge.py', 'score', fail='Forecast is exactly on the frozen threshold boundary-forecast')
    print('Prospective scorecard CLI checks passed')

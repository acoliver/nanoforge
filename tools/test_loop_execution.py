"""Exercise the opt-in execution loop in disposable Git repositories."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

source = Path(__file__).resolve().parents[1]
temp_root = source / '.scratch/test-tmp'
temp_root.mkdir(parents=True, exist_ok=True)

def fixture():
    temp = tempfile.TemporaryDirectory(dir=temp_root)
    root = Path(temp.name)
    for name in ('forge.py', 'nanoforge_predictions.py'):
        shutil.copy(source / name, root / name)
    (root / 'tools').mkdir()
    (root / 'studies').mkdir()
    (root / 'studies/index.json').write_text('[]\n')
    (root / 'audits').mkdir()
    (root / 'audits/queue-handoffs.json').write_text('{}\n')
    (root / 'studies/Fixture.lean').write_text('theorem fixture : 1 = 1 := rfl\n')
    (root / 'plans').mkdir()
    (root / 'predictions').mkdir()
    def run(*args, expected=0):
        result = subprocess.run(args, cwd=root, capture_output=True, text=True,
                                env=dict(os.environ, TMPDIR=str(temp_root), PYTHONPYCACHEPREFIX=str(temp_root / 'pycache')))
        if result.returncode != expected:
            raise RuntimeError((args, result.returncode, result.stdout, result.stderr))
        return result.stdout + result.stderr
    run('git', 'init', '-q')
    run('git', 'config', 'user.name', 'Test')
    run('git', 'config', 'user.email', 'test@example.invalid')
    def commit(message):
        run('git', 'add', '.')
        run('git', 'commit', '-qm', message)
    def study(key, script):
        plan = {field: 'fixture' for field in ('boundary','claim','regime','baseline','mechanism',
                'controls','metric','forecast','stop','holdout','budget','priority_before','priority_after')}
        plan.update(parent='root', command=json.dumps(['python3', 'tools/' + script]))
        (root / 'plans' / (key + '.json')).write_text(json.dumps(plan) + '\n')
    def prediction(key):
        run(sys.executable, 'forge.py', 'prior', key)
        path = root / 'predictions' / key / 'prior.json'
        data = json.loads(path.read_text())
        data.update(empirical_prior='fixture prior', prior_value=1, metric='fixture metric',
                    threshold=2, expected_side='above', control='fixture control')
        path.write_text(json.dumps(data, indent=2) + '\n')
        commit(key + ' prior')
        run(sys.executable, 'forge.py', 'forecast', key)
        path = root / 'predictions' / key / 'forecast.json'
        data = json.loads(path.read_text())
        lean = root / 'studies/Fixture.lean'
        data.update(forecast_value=3, measurement='fixture measurement',
                    lean='studies/Fixture.lean#fixture',
                    lean_sha256=hashlib.sha256(lean.read_bytes()).hexdigest(),
                    scope='fixture', assumptions='fixture')
        path.write_text(json.dumps(data, indent=2) + '\n')
        commit(key + ' forecast')
    def ready(scripts):
        (root / 'tools/runner.py').write_text(scripts)
        study('alpha-study', 'runner.py')
        study('bravo-study', 'runner.py')
        run(sys.executable, 'forge.py', 'render')
        commit('frozen plans and runner')
        prediction('alpha-study')
        prediction('bravo-study')
    return temp, root, run, commit, ready

valid = "import json\nprint(json.dumps({'status':'ok','controls_valid':True,'measurement':{'metric':'fixture','value':1.5,'unit':'count'}}))\n"
temp, root, run, commit, ready = fixture()
try:
    ready(valid)
    index = [{"id": "open-fixture", "state": "open", "claim": "fixture open question",
              "finding": "design only", "limits": "not measured", "next": "make a plan",
              "evidence": ["studies/Fixture.lean#fixture"]},
             {"id": "historical-fixture", "state": "test", "claim": "old fixture question",
              "finding": "spent", "limits": "closed", "next": "handoff",
              "evidence": ["studies/Fixture.lean#fixture"]}]
    (root / 'studies/index.json').write_text(json.dumps(index) + '\n')
    (root / 'audits/queue-handoffs.json').write_text(json.dumps(
        {"historical-fixture": "blocked by spent fixture"}) + '\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'open-fixture' in output and 'eligible to plan; not execution-ready' in output
    assert 'historical-fixture' in output and 'blocked by spent fixture' in output
    output = run(sys.executable, 'forge.py', 'loop')
    assert 'Open research questions and handoffs' in output and 'open-fixture' in output
    assert 'historical test' in output and 'blocked by spent fixture' in output
    output = run(sys.executable, 'forge.py', 'new', 'distinct-child', '--parent', 'open-fixture')
    assert 'plans/distinct-child.json' in output
    child_path = root / 'plans/distinct-child.json'
    child = json.loads(child_path.read_text())
    assert child['parent'] == 'open-fixture'
    child.update({field: 'fixture' for field in ('boundary','claim','regime','baseline','mechanism',
                 'controls','metric','forecast','stop','holdout','budget','command',
                 'priority_before','priority_after')})
    child_path.write_text(json.dumps(child) + '\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'distinct-child' in output and 'freeze a prior before mathematical work or measurement' in output

    (root / 'audits/queue-handoffs.json').write_text(json.dumps(
        {"open-fixture": "superseded; changed work requires a distinct child",
         "historical-fixture": "blocked by spent fixture"}) + '\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'open-fixture' in output and 'superseded; changed work requires a distinct child' in output
    assert 'eligible to plan; not execution-ready' not in output
    output = run(sys.executable, 'forge.py', 'loop')
    assert 'superseded; changed work requires a distinct child' in output

    (root / 'audits/predictive-exclusions.json').write_text(json.dumps([{
        'id': 'open-fixture', 'reason': 'fixture exclusion', 'evidence': 'studies/Fixture.lean',
        'prior_commit': '0' * 40}]) + '\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'open-fixture' in output and 'excluded from predictive credit' in output
    output = run(sys.executable, 'forge.py', 'loop')
    assert 'fixture exclusion' in output and 'open-fixture: open ·' not in output

    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '2')
    assert 'alpha-study: complete' in output and 'bravo-study: complete' in output
    assert (root / 'runs/loop/alpha-study.json').is_file()
    assert (root / 'runs/loop/bravo-study.json').is_file()
    assert not (root / 'outcomes/alpha-study.json').exists()
    run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '2', expected=1)

    (root / 'audits/queue-handoffs.json').write_text(json.dumps(
        {"alpha-study": "blocked until a distinct child", "bravo-study": "blocked until a distinct child"}) + '\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'alpha-study' in output and 'blocked/superseded' in output
    output = run(sys.executable, 'forge.py', 'loop')
    assert 'blocked until a distinct child' in output
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '2')
    assert 'Queue finished: 0 study(s) launched' in output
finally:
    temp.cleanup()

temp, root, run, commit, ready = fixture()
try:
    ready("import time\ntime.sleep(3)\n")
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '1', '--max-studies', '2')
    assert 'alpha-study: timeout' in output and 'Queue stopped' in output
    assert not (root / 'runs/loop/bravo-study.json').exists()
    assert (root / 'runs/loop/alpha-study.json').is_file()
finally:
    temp.cleanup()

temp, root, run, commit, ready = fixture()
try:
    ready("import json\nprint(json.dumps({'status':'ok','controls_valid':False,'measurement':{'metric':'fixture','value':1,'unit':'count'}}))\n")
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '2')
    assert 'alpha-study: controls-failed' in output and 'Queue stopped' in output
    assert not (root / 'runs/loop/bravo-study.json').exists()
finally:
    temp.cleanup()

temp, root, run, commit, ready = fixture()
try:
    ready("print('not an adapter result')\n")
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '2')
    assert 'alpha-study: invalid-measurement' in output and 'Queue stopped' in output
    assert not (root / 'runs/loop/bravo-study.json').exists()
finally:
    temp.cleanup()

temp, root, run, commit, ready = fixture()
try:
    ready("raise SystemExit(7)\n")
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '2')
    assert 'alpha-study: failed' in output and 'status 7' in output and 'Queue stopped' in output
    assert not (root / 'runs/loop/bravo-study.json').exists()
finally:
    temp.cleanup()

temp, root, run, commit, ready = fixture()
try:
    ready(valid)
    (root / 'audits/queue-handoffs.json').write_text(json.dumps({'bravo-study': 'fixture blocked'}) + '\n')
    commit('block unrelated fixture study')
    key = 'alpha-study'
    manifest = root / 'studies/count-unigram-committed256/ordered-identities.json'
    approval = root / 'studies/count-unigram-committed256/approval.json'
    manifest.parent.mkdir(parents=True)
    (root / 'audits/execution-prerequisites.json').write_text(json.dumps({key: {
        'manifest': str(manifest.relative_to(root)), 'approval': str(approval.relative_to(root)),
        'manifest_digest_field': 'manifest_sha256', 'study_id_field': 'study_id',
        'approval_required': True,
        'approved_field': 'approved', 'reviewer_field': 'reviewer',
        'author_field': 'author', 'independent_field': 'independent',
        'independent_reviewer_required': True}}) + '\n')

    output = run(sys.executable, 'forge.py', 'next')
    assert key in output and 'waiting for committed' in output
    output = run(sys.executable, 'forge.py', 'loop')
    assert key in output and 'waiting for committed' in output
    assert 'Run only the frozen plan for ' + key not in output
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '1')
    assert key + ': waiting;' in output and 'Queue finished: 0 study(s) launched' in output, output
    assert not (root / 'runs/loop/alpha-study.json').exists()

    manifest.write_text('{"ordered_ids":["fixture"]}\n')
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    approval.write_text(json.dumps({'study_id': key, 'approved': True, 'manifest_sha256': digest,
                                    'independent': True, 'reviewer': 'Reviewer',
                                    'author': 'Author'}) + '\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'waiting for committed' in output
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '1')
    assert key + ': waiting;' in output
    commit('commit prerequisite files')

    manifest.write_text('{"ordered_ids":["tampered"]}\n')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'waiting for committed' in output
    commit('tamper manifest')
    output = run(sys.executable, 'forge.py', 'loop')
    assert 'waiting for valid independent approval' in output
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '1')
    assert key + ': waiting;' in output
    assert not (root / 'runs/loop/alpha-study.json').exists()

    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    approval.write_text(json.dumps({'study_id': key, 'approved': False, 'manifest_sha256': digest,
                                    'independent': True, 'reviewer': 'Reviewer',
                                    'author': 'Author'}) + '\n')
    commit('reject tampered manifest')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'waiting for valid independent approval' in output

    approval.write_text(json.dumps({'study_id': key, 'approved': True, 'manifest_sha256': digest,
                                    'independent': True, 'reviewer': 'Author',
                                    'author': 'Author'}) + '\n')
    commit('reject self approval')
    output = run(sys.executable, 'forge.py', 'next')
    assert 'waiting for valid independent approval' in output

    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '1')
    assert key + ': waiting;' in output
    assert not (root / 'runs/loop/alpha-study.json').exists()

    approval.write_text(json.dumps({'study_id': key, 'approved': True, 'manifest_sha256': digest,
                                    'independent': True, 'reviewer': 'Reviewer',
                                    'author': 'Author'}) + '\n')
    commit('approve exact manifest')
    output = run(sys.executable, 'forge.py', 'next')
    assert key in output and 'waiting:' not in output
    audit = root / 'audits/execution-prerequisites.json'
    rules = json.loads(audit.read_text())
    del rules[key]['manifest']
    local = root / 'runs/holdout/alpha-study/ordered-identities.json'
    rules[key]['local_manifest'] = str(local.relative_to(root))
    audit.write_text(json.dumps(rules))
    (root / '.gitignore').write_text('runs/\n')
    commit('require a private manifest')
    assert 'waiting for private local manifest' in run(sys.executable, 'forge.py', 'next')
    local.parent.mkdir(parents=True)
    local.symlink_to(manifest)
    assert 'waiting for private local manifest' in run(sys.executable, 'forge.py', 'next')
    local.unlink()
    local.write_bytes(b'')
    assert 'waiting for private local manifest' in run(sys.executable, 'forge.py', 'next')
    local.write_bytes(b'altered')
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '1')
    assert key + ': waiting;' in output and not (root / 'runs/loop/alpha-study.json').exists()
    local.write_bytes(manifest.read_bytes())
    run('git', 'add', '-f', str(local))
    assert 'waiting for private local manifest' in run(sys.executable, 'forge.py', 'next')
    run('git', 'restore', '--staged', str(local))
    assert not run('git', 'ls-files', str(local))
    output = run(sys.executable, 'forge.py', 'loop', '--run', '--seconds', '10', '--max-studies', '1')
    assert key + ': complete' in output
finally:
    temp.cleanup()

print('Bounded execution loop checks passed')

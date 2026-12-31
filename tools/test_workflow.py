"""Test plan and outcome integrity in an isolated, disposable Git repository."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)

    def run(*args, fail=None):
        p = subprocess.run(args, cwd=tmp, capture_output=True, text=True)
        if (not fail and p.returncode) or (fail and (not p.returncode or fail not in p.stderr)):
            raise RuntimeError((args, p.stdout, p.stderr))

    def forge(*args, **kwargs):
        run(sys.executable, 'forge.py', *args, **kwargs)

    def commit():
        run('git','add','.')
        run('git','-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','test')

    run('git','init','-q')
    shutil.copy('forge.py',tmp)
    shutil.copy('nanoforge_predictions.py',tmp)
    (base/'studies').mkdir()
    (base/'studies/index.json').write_text('[]')
    forge('render')
    forge('new','example')
    plan = base/'plans/example.json'
    forge('lint',fail='Complete')
    obj = json.loads(plan.read_text())
    plan.write_text(json.dumps({k:'sample' if k!='parent' else 'root' for k in obj}))
    commit()
    forge('record','example')
    outcome = base/'outcomes/example.json'
    obj = json.loads(outcome.read_text())
    obj = {k:'observed' if v=='TODO' else v for k,v in obj.items()}
    obj.update(decision='stop',evidence=['studies/Example.lean#missing'])
    (base/'studies/Example.lean').write_text('theorem ok : 1 = 1 := rfl')
    outcome.write_text(json.dumps(obj))
    forge('lint',fail='Unknown declaration')
    obj.update(evidence=['studies/Example.lean#ok'])
    outcome.write_text(json.dumps(obj))
    commit()
    forge('history')
    plan.write_text(plan.read_text().replace('sample','changed'))
    forge('lint',fail='changed plan')
    print('Workflow checks passed, including missing lemma and rewritten plan controls')

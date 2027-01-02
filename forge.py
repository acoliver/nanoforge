"""One queue for LLxprt and human researchers. Python 3.10+, standard library."""
from pathlib import Path
import argparse
import math
import hashlib
import json
import os
import re
import subprocess as sp
import sys
import time
import nanoforge_predictions as predictions

os.chdir(Path(__file__).resolve().parent)
fields = ('parent','boundary','claim','regime','baseline','mechanism','controls',
          'metric','forecast','stop','holdout','budget','command','priority_before','priority_after')
result_fields = ('plan_sha256','revision','observations','mechanism','quality','cost','decision',
                 'limits','next','evidence')
decisions = ('advance','stop','inconclusive','replicate')
states = ('open','stop','excluded','test','audit')
slug = re.compile('[a-z][a-z0-9-]{2,63}')

def require(cond, msg):
    if not cond:
        sys.exit(msg)

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.parent.mkdir(exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(path)

def evidence(ref):
    name, _, lemma = ref.partition('#')
    path = Path(name)
    require(path.is_file() and Path.cwd() in path.resolve().parents, 'Missing local evidence '+ref)
    if lemma:
        require(re.search(r'\b(?:theorem|def|lemma)\s+'+re.escape(lemma)+r'\b', path.read_text()),
                'Unknown declaration '+ref)

def validate(obj, keys, ident):
    require(set(obj) == set(keys), 'Unexpected or missing fields in '+ident)
    for k in keys:
        if k != 'evidence':
            require(isinstance(obj[k],str) and obj[k].strip() and 'TODO' not in obj[k],
                    'Complete '+ident+' / '+k)
    if 'evidence' in keys:
        require(isinstance(obj['evidence'],list) and obj['evidence'], 'Missing evidence '+ident)
        for ref in obj['evidence']:
            evidence(ref)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def git(*args):
    return sp.check_output(['git',*args])

def catalog(history=False):
    rows = read(Path('studies/index.json'))
    index = {}
    for r in rows:
        validate(r, ('id','state','claim','finding','limits','next','evidence'), 'study')
        key = r['id']
        require(slug.fullmatch(key) and key not in index and r['state'] in states, 'Invalid study '+key)
        index[key] = r
    plans = {f.stem:f for f in Path('plans').glob('*.json')}
    outcomes = {f.stem:f for f in Path('outcomes').glob('*.json')}
    require(outcomes.keys() <= plans.keys(), 'Orphan result')
    for key, f in sorted(plans.items()):
        p = read(f)
        validate(p, fields, key)
        require(slug.fullmatch(key) and key not in index, 'Invalid id '+key)
        require(p['parent'] == 'root' or p['parent'] in index or p['parent'] in plans, 'Unknown parent '+key)
        chain = {key}
        parent = p['parent']
        while parent in plans:
            require(parent not in chain, 'Parent cycle '+key)
            chain.add(parent)
            parent = read(plans[parent])['parent']
        if key in outcomes:
            result = read(outcomes[key])
            validate(result, result_fields, key)
            require(result['decision'] in decisions and re.fullmatch('[0-9a-f]{40}',result['revision'])
                    and result['plan_sha256'] == digest(f), 'Invalid result or changed plan '+key)
            if history:
                require(git('show',result['revision']+':'+str(f)) == f.read_bytes(), 'Uncommitted plan '+key)
                sp.run(['git','merge-base','--is-ancestor',result['revision'],'HEAD'],check=True)
            index[key] = dict(p, state=result['decision'], outcome=result)
        else:
            index[key] = dict(p, state='planned')
    return index

def render():
    lines = ['# Research register', '',
             'Historical studies and open leads. Run `python3 forge.py list` for new plans and outcomes too.',
             '', 'Each stop applies to its stated regime. An exclusion requires the stated assumptions. An audit can only check recorded evidence.', '']
    for r in read(Path('studies/index.json')):
        refs = []
        for ref in r['evidence']:
            path, _, decl = ref.partition('#')
            link = os.path.relpath(path, 'studies')
            if decl:
                number = next(i for i, line in enumerate(Path(path).read_text().splitlines(),1)
                              if re.search(r'\b(?:theorem|def|lemma)\s+'+re.escape(decl)+r'\b',line))
                link += '#L'+str(number)
            refs.append(f'[{decl or Path(path).name}]({link})')
        lines += [f"## {r['id']} · {r['state']}", '', '**'+r['claim']+'**', '', r['finding'],
                  '', r['limits'], '', '**Next.** '+r['next'], '', ' · '.join(refs), '']
    return '\n'.join(lines)

def queue_status(key, row, handoffs):
    state = row['state']
    if state == 'open':
        if key in handoffs:
            return 'open · handoff: ' + handoffs[key]
        return 'open · eligible to plan; not execution-ready'
    if state in ('test', 'advance', 'replicate'):
        handoff = handoffs.get(key, 'historical register state; inspect its linked study handoff before a new child')
        return f'historical {state} · handoff: {handoff}'
    if state != 'planned':
        return state
    if key in handoffs:
        return 'blocked/superseded · handoff: ' + handoffs[key]
    prior = Path('predictions', key, 'prior.json')
    forecast = Path('predictions', key, 'forecast.json')
    outcome = Path('outcomes', key + '.json')
    if outcome.exists():
        return 'closed by formal outcome'
    if prior.exists() and not forecast.exists():
        return 'awaiting forecast freeze; no measurement may run'
    if not prior.exists():
        return 'plan committed; freeze a prior before mathematical work or measurement'
    return 'forecast frozen; execution requires manual review and explicit --run'


def execution_prerequisite_status(key):
    audit_path = Path('audits/execution-prerequisites.json')
    if not audit_path.exists():
        return None
    prerequisites = read(audit_path)
    if key not in prerequisites:
        return None
    prerequisite = prerequisites[key]
    approval = Path(prerequisite['approval'])
    private = 'local_manifest' in prerequisite
    manifest = Path(prerequisite['local_manifest' if private else 'manifest'])
    for path in ((approval,) if private else (manifest, approval)):
        if not path.is_file():
            return 'waiting for committed ' + str(path)
        try:
            committed_file(path)
        except SystemExit:
            return 'waiting for committed ' + str(path)
    if private:
        # Never open private identities during queue inspection before signoff.
        if (not manifest.is_file() or manifest.is_symlink()
                or not manifest.resolve().is_relative_to(Path.cwd() / 'runs' / 'holdout')
                or not manifest.stat().st_size
                or sp.run(['git', 'check-ignore', '-q', '--', str(manifest)]).returncode != 0):
            return 'waiting for private local manifest'
    manifest_digest = digest(manifest)
    approval_data = read(approval)
    digest_field = prerequisite['manifest_digest_field']
    reviewer_field = prerequisite['reviewer_field']
    author_field = prerequisite['author_field']
    independent_field = prerequisite['independent_field']
    approved_field = prerequisite['approved_field']
    study_id_field = prerequisite['study_id_field']
    if not isinstance(approval_data, dict):
        return 'waiting for valid independent approval of exact manifest digest'
    reviewer = approval_data.get(reviewer_field)
    author = approval_data.get(author_field)
    if (approval_data.get(approved_field) is not True
            or approval_data.get(study_id_field) != key
            or approval_data.get(digest_field) != manifest_digest
            or approval_data.get(independent_field) is not True
            or not isinstance(reviewer, str) or not reviewer.strip()
            or not isinstance(author, str) or not author.strip()
            or reviewer.strip() == author.strip()
            or set(approval_data) != {study_id_field, approved_field, independent_field,
                                      reviewer_field, author_field, digest_field}):
        return 'waiting for valid independent approval of exact manifest digest'
    return None


def loop():
    rows = catalog()
    excluded_ids = set(predictions.audit_exclusions())
    handoffs = read(Path('audits/queue-handoffs.json'))
    queued = [(key, row) for key, row in rows.items()
              if row['state'] in ('planned', 'open', 'test', 'advance', 'replicate')
              and key not in excluded_ids]
    print('NanoForge loop · read-only preflight')
    print('Open research questions and handoffs (planning is child-specific):')
    for key, row in queued:
        if row['state'] == 'open':
            print(f"  {key}: {queue_status(key, row, handoffs)} · {row['claim']}")
    print('Committed plans and execution eligibility:')
    if not queued:
        print('  none')
    for key, row in queued:
        if row['state'] == 'open':
            continue
        status = queue_status(key, row, handoffs)
        prerequisite = execution_prerequisite_status(key)
        if prerequisite:
            status += ' · ' + prerequisite
        print(f"  {key}: {status} · {row.get('claim', '')}")

    print('Prediction phase preflight and forecast scorecard:')
    predictions.score()
    pending = []
    root = Path('predictions')
    if root.exists():
        for prior_path in sorted(root.glob('*/prior.json')):
            key = prior_path.parent.name
            forecast_path = prior_path.parent / 'forecast.json'
            result_path = prior_path.parent / 'result.json'
            if key in handoffs:
                pending.append((key, handoffs[key]))
            elif not forecast_path.exists() and (Path('outcomes') / f'{key}.json').exists():
                pending.append((key, 'blocked/closed by formal outcome; use its linked handoff'))
            elif not forecast_path.exists():
                pending.append((key, f'python3 forge.py forecast {key}'))
            elif not result_path.exists():
                prerequisite = execution_prerequisite_status(key)
                if prerequisite:
                    pending.append((key, 'waiting: ' + prerequisite))
                else:
                    pending.append((key, f'Run only the frozen plan for {key}; commit evidence, then run '
                                         f'`python3 forge.py adjudicate {key}`'))
    if pending:
        print('Next prediction-stage actions:')
        for key, action in pending:
            print(f'  {key}: {action}')

    planned = [(key, row) for key, row in queued
               if row['state'] == 'planned' and key not in handoffs
               and not Path('predictions', key, 'prior.json').exists()]
    awaiting_forecast = [(key, row) for key, row in queued
                         if row['state'] == 'planned' and key not in handoffs
                         and Path('predictions', key, 'prior.json').exists()
                         and not Path('predictions', key, 'forecast.json').exists()
                         and not Path('outcomes', key + '.json').exists()]
    if awaiting_forecast:
        key, _ = awaiting_forecast[0]
        print(f"Next forge action: freeze the committed prior for `{key}` with `python3 forge.py forecast {key}`; this is not authorization to measure.")
    elif planned:
        key, _ = planned[0]
        print(f"Next forge action: inspect `{key}` with `python3 forge.py show {key}`; "
              'complete its plan and controls before freezing a prior.')
    elif not pending:
        print('Next forge action: review the research register and select one unblocked question.')
    print('No experiment or external command was run.')

def committed_file(path):
    name = str(path)
    require(sp.run(['git', 'cat-file', '-e', 'HEAD:' + name], stdout=sp.DEVNULL,
                   stderr=sp.DEVNULL).returncode == 0, 'Uncommitted execution input ' + name)
    require(git('show', 'HEAD:' + name) == path.read_bytes(), 'Changed execution input ' + name)

def execution_command(plan, key):
    try:
        argv = json.loads(plan['command'])
    except (TypeError, json.JSONDecodeError):
        sys.exit('Execution command must be a JSON argv array for ' + key)
    require(isinstance(argv, list) and len(argv) >= 2 and all(isinstance(arg, str) and arg for arg in argv),
            'Execution command must be a nonempty argv array for ' + key)
    require(argv[0] == 'python3', 'Execution command must start with python3 for ' + key)
    script = Path(argv[1])
    require(not script.is_absolute() and script.parts[:1] == ('tools',) and script.suffix == '.py'
            and script.is_file() and not script.is_symlink()
            and script.resolve().is_relative_to(Path('tools').resolve()),
            'Only local tools/*.py scripts may run: ' + key)
    committed_file(script)
    return [sys.executable, *argv[1:]], script

def measurement_status(stdout):
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return 'invalid-measurement'
    if (not isinstance(result, dict) or set(result) != {'status', 'controls_valid', 'measurement'}
            or result['status'] != 'ok' or type(result['controls_valid']) is not bool
            or not isinstance(result['measurement'], dict)
            or set(result['measurement']) != {'metric', 'value', 'unit'}):
        return 'invalid-measurement'
    measurement = result['measurement']
    if (not isinstance(measurement['metric'], str) or not measurement['metric'].strip()
            or type(measurement['value']) not in (int, float) or not math.isfinite(measurement['value'])
            or not isinstance(measurement['unit'], str) or not measurement['unit'].strip()):
        return 'invalid-measurement'
    return 'complete' if result['controls_valid'] else 'controls-failed'

def run_queue(seconds, max_studies):
    require(type(seconds) is int and seconds > 0, '--seconds must be a positive finite integer')
    require(type(max_studies) is int and max_studies > 0, '--max-studies must be a positive integer')
    rows = catalog(history=True)
    initial_head = git('rev-parse', 'HEAD').decode().strip()
    archive = Path('archive/predictions/optimizer-sensitivity-attempts.json')
    archived_ids = {attempt['id'] for attempt in read(archive)} if archive.exists() else set()
    excluded_ids = set(predictions.audit_exclusions())
    handoffs = read(Path('audits/queue-handoffs.json'))
    candidates = [(key, row) for key, row in sorted(rows.items()) if row['state'] == 'planned'
                  and key not in archived_ids and key not in excluded_ids and key not in handoffs
                  and Path('predictions', key, 'prior.json').is_file()
                  and Path('predictions', key, 'forecast.json').is_file()
                  and execution_prerequisite_status(key) is None
                  and not Path('predictions', key, 'result.json').exists()]
    waiting = [(key, execution_prerequisite_status(key)) for key, row in sorted(rows.items())
               if row['state'] == 'planned' and execution_prerequisite_status(key) is not None]
    for key, reason in waiting:
        print(f'{key}: waiting; {reason}; no command launched.')
    launched = 0
    root = Path('runs/loop')
    for key, row in candidates:
        if launched >= max_studies:
            break
        prior = Path('predictions', key, 'prior.json')
        forecast = Path('predictions', key, 'forecast.json')
        predictions.score()
        plan_path = Path('plans', key + '.json')
        argv, script = execution_command(read(plan_path), key)
        for path in (plan_path, prior, forecast):
            committed_file(path)
        require(git('rev-parse', 'HEAD').decode().strip() == initial_head,
                'HEAD changed before execution; stop and inspect ' + key)
        record_path = root / (key + '.json')
        marker = root / (key + '.running')
        require(not record_path.exists() and not marker.exists(),
                'Study already has execution evidence or is running: ' + key)
        root.mkdir(parents=True, exist_ok=True)
        with marker.open('x') as f:
            json.dump({'study': key, 'head': initial_head, 'status': 'running'}, f)
            f.write('\n')
        started = time.monotonic()
        status = 'failed'
        detail = ''
        stdout = ''
        stderr = ''
        try:
            proc = sp.run(argv, capture_output=True, text=True, timeout=seconds, check=False)
            stdout, stderr = proc.stdout, proc.stderr
            if proc.returncode:
                detail = 'script exited with status ' + str(proc.returncode)
            else:
                status = measurement_status(stdout)
                detail = ('valid measurement; adjudication remains manual' if status == 'complete'
                          else 'controls failed' if status == 'controls-failed'
                          else 'stdout did not match the adapter protocol')
        except sp.TimeoutExpired as error:
            status = 'timeout'
            detail = 'per-run wall budget exceeded'
            stdout = error.stdout.decode(errors='replace') if isinstance(error.stdout, bytes) else (error.stdout or '')
            stderr = error.stderr.decode(errors='replace') if isinstance(error.stderr, bytes) else (error.stderr or '')
        finally:
            require(git('rev-parse', 'HEAD').decode().strip() == initial_head,
                    'HEAD changed during execution; stop and inspect ' + key)
            for path in (plan_path, prior, forecast, script):
                committed_file(path)
        evidence = {'study': key, 'head': initial_head, 'status': status, 'detail': detail,
                    'elapsed_seconds': round(time.monotonic() - started, 3), 'argv': argv,
                    'stdout': stdout, 'stderr': stderr}
        with record_path.open('x') as f:
            json.dump(evidence, f, indent=2, ensure_ascii=False)
            f.write('\n')
        marker.unlink()
        launched += 1
        print(f'{key}: {status}; {detail}; local evidence {record_path}')
        if status != 'complete':
            print('Queue stopped; no later study was launched.')
            return
    print(f'Queue finished: {launched} study(s) launched; evidence is local and requires manual adjudication.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['list','next','show','new','record','lint','check','history','render',
                                          'prior','forecast','adjudicate','score','loop'])
    parser.add_argument('id', nargs='?')
    parser.add_argument('--parent',default='root')
    parser.add_argument('--run', action='store_true', help='explicitly run eligible local studies')
    parser.add_argument('--seconds', type=int, help='finite wall timeout per study')
    parser.add_argument('--max-studies', type=int, help='maximum studies to launch')
    args = parser.parse_args()
    if args.action == 'prior':
        predictions.create_prior(args.id)
        return
    if args.action == 'forecast':
        predictions.create_forecast(args.id)
        return
    if args.action == 'adjudicate':
        predictions.create_result(args.id)
        return
    if args.action == 'score':
        predictions.score()
        return
    if args.action == 'loop':
        if args.run:
            require(args.seconds is not None and args.max_studies is not None,
                    '--run requires --seconds and --max-studies')
            run_queue(args.seconds, args.max_studies)
        else:
            require(args.seconds is None and args.max_studies is None,
                    '--seconds and --max-studies require --run')
            loop()
        return
    rows = catalog(args.action == 'history')
    key = args.id
    if args.action in ('list','next'):
        handoffs = read(Path('audits/queue-handoffs.json')) if args.action == 'next' else {}
        excluded_ids = set(predictions.audit_exclusions()) if args.action == 'next' else set()
        for name, r in rows.items():
            if args.action == 'next' and r['state'] not in ('planned','open','test','advance','replicate'):
                continue
            if args.action == 'next':
                exclusion = ' · excluded from predictive credit' if name in excluded_ids else ''
                status = queue_status(name, r, handoffs)
                prerequisite = execution_prerequisite_status(name)
                if prerequisite:
                    status += ' · waiting: ' + prerequisite
                print(f"{r['state']:13} {name:24} {status}{exclusion} · {r.get('claim', '')}")
            else:
                print(f"{r['state']:13} {name:24} {r['claim']}")
    elif args.action == 'render':
        Path('studies/README.md').write_text(render())
    elif args.action in ('lint','check','history'):
        require(Path('studies/README.md').read_text() == render(), 'Regenerate with python3 forge.py render')
        print(len(rows), 'validated records', flush=True)
        if args.action == 'check':
            sp.run([sys.executable,"tools/test_workflow.py"],check=True)
            sp.run([sys.executable,"tools/test_predictions.py"],check=True)
            sp.run([sys.executable,"tools/test_loop_execution.py"],check=True)
            sp.run([sys.executable,"tools/test_eligibility_runner.py"],check=True)
            sp.run([sys.executable,"tools/test_stride_spectrum_preflight.py"],check=True)
            sp.run([sys.executable,'tools/check.py'],check=True)
    elif args.action == 'new':
        require(key and slug.fullmatch(key) and key not in rows, 'Supply a fresh lower-case slug')
        require(args.parent in rows or args.parent == 'root', 'Unknown parent')
        write(Path('plans',key+'.json'), dict({k:'TODO' for k in fields},parent=args.parent))
    else:
        require(key in rows, 'Supply a known id')
        if args.action == 'show':
            print(json.dumps(rows[key],indent=2,ensure_ascii=False))
        else:
            require(rows[key]['state']=='planned', 'Record a fresh plan only')
            f = Path('plans',key+'.json')
            require(git('show','HEAD:'+str(f)) == f.read_bytes(), 'Commit the forecast first')
            write(Path('outcomes',key+'.json'),dict({k:'TODO' for k in result_fields},
                  revision=git('rev-parse','HEAD').decode().strip(),plan_sha256=digest(f),evidence=[]))

if __name__ == '__main__':
    main()

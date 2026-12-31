"""One queue for LLxprt and human researchers. Python 3.10+, standard library."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import sys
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

def loop():
    rows = catalog()
    queued = [(key, row) for key, row in rows.items()
              if row['state'] in ('planned', 'test', 'advance', 'replicate')]
    print('NanoForge loop · read-only preflight')
    print('Active plans and blockers:')
    if not queued:
        print('  none')
    for key, row in queued:
        blocker = ('no outcome yet; implement and validate controls before any measurement'
                   if row['state'] == 'planned' else 'review next step')
        print(f"  {key}: {row['state']} · {row['claim']} · {blocker}")

    print('Prediction phase preflight and forecast scorecard:')
    predictions.score()
    pending = []
    root = Path('predictions')
    if root.exists():
        for prior_path in sorted(root.glob('*/prior.json')):
            key = prior_path.parent.name
            forecast_path = prior_path.parent / 'forecast.json'
            result_path = prior_path.parent / 'result.json'
            if not forecast_path.exists():
                pending.append((key, f'python3 forge.py forecast {key}'))
            elif not result_path.exists():
                pending.append((key, f'Run only the frozen plan for {key}; commit evidence, then run '
                                     f'`python3 forge.py adjudicate {key}`'))
    if pending:
        print('Next prediction-stage actions:')
        for key, action in pending:
            print(f'  {key}: {action}')

    planned = [(key, row) for key, row in queued if row['state'] == 'planned']
    if planned:
        key, _ = planned[0]
        print(f"Next forge action: inspect `{key}` with `python3 forge.py show {key}`; "
              'implement and validate its controls, then commit the complete test before measurement.')
    elif not pending:
        print('Next forge action: review the research register and select one unblocked question.')
    print('No experiment or external command was run.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['list','next','show','new','record','lint','check','history','render',
                                          'prior','forecast','adjudicate','score','loop'])
    parser.add_argument('id', nargs='?')
    parser.add_argument('--parent',default='root')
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
        loop()
        return
    rows = catalog(args.action == 'history')
    key = args.id
    if args.action in ('list','next'):
        for name, r in rows.items():
            if args.action == 'next' and r['state'] not in ('planned','test','advance','replicate'):
                continue
            print(f"{r['state']:13} {name:24} {r['claim']}")
    elif args.action == 'render':
        Path('studies/README.md').write_text(render())
    elif args.action in ('lint','check','history'):
        require(Path('studies/README.md').read_text() == render(), 'Regenerate with python3 forge.py render')
        print(len(rows), 'validated records', flush=True)
        if args.action == 'check':
            sp.run([sys.executable,"tools/test_workflow.py"],check=True)
            sp.run([sys.executable,"tools/test_predictions.py"],check=True)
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

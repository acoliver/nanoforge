"""Run from repository root. Verify historical proofs independently of the core."""
import json
import csv
import re
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
import os
from pathlib import Path


def check(cmd, **kwargs):
    p = sp.run(cmd, text=True, stdout=sp.PIPE, stderr=sp.STDOUT, **kwargs)
    if p.returncode or "uses 'sorry'" in p.stdout:
        sys.exit(p.stdout)
    print('\n'.join(x for x in p.stdout.splitlines() if 'depends on axioms' not in x
                    and 'does not depend on any axioms' not in x), flush=True)


sources = sorted(Path('studies').rglob('*.lean'))
core = sorted(Path('NanoForge').rglob('*.lean'))
for f in [*core, *sources, Path('NanoForge.lean'), *Path('tools').glob('*.lean')]:
    if re.search(r'\b(sorry|admit|axiom|native_decide|implemented_by)\b', f.read_text()):
        sys.exit(f"Forbidden shortcut or unreviewed declaration in {f}")
for f in core:
    if f'import {".".join(f.with_suffix("").parts)}' not in Path('NanoForge.lean').read_text():
        sys.exit(f"Add {f} to NanoForge.lean")
check(['lake', 'build', 'probe'])
check(['lake', 'env', 'lean', 'tools/Audit.lean'])
with tempfile.TemporaryDirectory() as tmp:
    mods = []
    core_path = Path('.lake/build/lib/lean').resolve()
    env = dict(os.environ, LEAN_PATH=os.pathsep.join((tmp, str(core_path))))
    # Study modules live outside the core. These two import earlier modules.
    for f in sorted(sources, key=lambda f: f.stem in ('Records', 'D22')):
        if f.stem in mods:
            sys.exit(f'Duplicate study module {f.stem}')
        mods.append(f.stem)
        print("Checking", f, flush=True)
        shutil.copy(f, tmp)
        check(['lean', '-o', f.stem+'.olean', f.name], cwd=tmp, env=env)
    audit = Path('tools/Audit.lean').read_text()
    audit = audit.replace('import NanoForge', '\n'.join('import '+m for m in mods))
    audit = audit.replace('(`NanoForge).isPrefixOf mod', '#['+', '.join('`'+m for m in mods)+'].contains mod')
    Path(tmp, 'Verify.lean').write_text(audit)
    check(['lean', 'Verify.lean'], cwd=tmp, env=env)

for name, means in [('pilot', (3.0692,3.2878,3.3238)), ('larger', (2.9262,3.0219,3.0395))]:
    rows = [json.loads(line) for line in Path('studies/sparse', name+'.jsonl').read_text().splitlines()]
    if len(rows) != 18 or any(abs(statistics.mean(x['bpb'] for x in rows[i::3]) - m) > .000051
                             for i, m in enumerate(means)):
        sys.exit(f'{name} summary mismatch')
    for i in range(0,18,3):
        a,b,c = rows[i:i+3]
        if ([x['arm'] for x in (a,b,c)] != ['dense','mask','runtime'] or
            not a['seed'] == b['seed'] == c['seed'] or a['bpb'] >= min(b['bpb'], c['bpb'])):
            sys.exit(f'{name} pairing mismatch')
for name, gap in [('direct',.02940), ('matched',.03110)]:
    rows = list(csv.DictReader(Path('studies/phase',name+'.csv').read_text().splitlines()))
    if (len(rows) != 6 or any(int(r['passed']) for r in rows)
        or abs(statistics.mean(float(r['gap']) for r in rows)-gap) > .0000051):
        sys.exit(f'{name} phase summary mismatch')
print('Verified sparse and phase summaries')

head = json.loads(Path('studies/head/cpu.json').read_text())['rows']
if (len(head) != 6 or {(r['seed'],r['tile']) for r in head}
        != {(s,t) for s in (3101,3102,3103) for t in (64,257)}):
    sys.exit('Incomplete head diagnostic')
for row in head:
    if not (row['noop'] == 0 and row['omission'] > .001 and row['loss_gap'] <= 2e-6
            and row['gradient'][0] <= 2e-5 and row['weight'][0] <= 2e-4 and row['next_logits'] <= .002):
        sys.exit('Recorded result no longer matches frozen head forecast')
print('Verified six recorded head comparisons')

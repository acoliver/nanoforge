"""Normalize public log numbers for kernel checks. No torch, model or test prompts."""
import sys, csv, re, math, io, zipfile, json, hashlib
from fractions import Fraction as F
from pathlib import Path
if len(sys.argv)>1:
    import yaml
    z=zipfile.ZipFile(sys.argv[1])
    tasks=yaml.safe_load(z.read('eval_bundle/core.yaml'))['icl_tasks']
    base={r['Eval Task']:F(r['Random baseline'])*10 for r in csv.DictReader(z.read('eval_bundle/eval_meta_data.csv').decode().splitlines())}
    rows={}
    for t in tasks:
        name=t['label']
        n=sum(1 for _ in z.open('eval_bundle/eval_data/'+t['dataset_uri']))
        assert base[name].denominator==1
        rows[name]=[n,int(base[name])]
    Path('bundle.json').write_text(json.dumps(rows,indent=2)+'\n')
sizes=json.loads(Path('bundle.json').read_text())
def to4(x):
    z=F(x)*10000
    assert z.denominator==1
    return int(z)
d=math.lcm(*(m*(1000-b) for n,b in sizes.values() for m in [n,min(n,500)]))
o=['import Audit','open Audit','namespace Records','set_option maxRecDepth 10000','set_option maxHeartbeats 4000000',f'def scale : Int := {d}']
checks=[]
for tag in ['d14','d22','d24']:
    s=Path(tag+'.log').read_text()
    data=re.findall(r'Evaluating: (\S+).*?accuracy: ([\d.]+) \| centered: ([\d.-]+)',s)
    scores=re.findall(r'Step (\d+) \| CORE metric: ([\d.]+)',s)
    assert len(data)==22*len(scores)
    for idx,(step,score) in enumerate(scores):
        key=tag+'s'+step
        batch=data[idx*22:idx*22+22]
        assert [name for name,a,c in batch]==list(sizes)
        o.append(f'def {key} : List Row := [')
        nums=[]
        for i,(name,a,c) in enumerate(batch):
            n,b=sizes[name]; m=min(500,n)
            k=round(F(a)*m)
            nums.append(F(1000*k-b*m,(1000-b)*m))
            o.append(f'  ⟨{n}, {b}, {to4(a)}, {to4(c)}⟩'+(',' if i<21 else ']')+' -- '+name)
        print(key,score,'from proposed counts',float(sum(nums)/22))
        o.extend([f'theorem {key}_ok : valid scale {key} {to4(score)} = true ∧',
                  f'    0 < ({key}.filter impossible).length := by decide +kernel',
                  f'#print axioms {key}_ok'])
        if tag=='d22' and int(step)==17000: last=key
o.append(f"""
def finalRows := {last}
theorem finalSizes :
    (finalRows.map size).sum = 9345 ∧
    (finalRows.map Row.n).sum = 91037 ∧
    (finalRows.filter impossible).length = 10 ∧
    (finalRows.filter (fun r => r.chance == 620)).length = 1 := by decide +kernel
theorem sensitivity :
    beats scale finalRows size hits = true ∧
    beats scale finalRows size twoFewer = false ∧
    finalRows.all (fun r => decide (0 ≤ twoFewer r ∧ twoFewer r ≤ size r)) = true := by decide +kernel
theorem bothPossible :
    completion finalRows (shift (-20)) = true ∧
    completion finalRows (shift 20) = true ∧
    beats scale finalRows Row.n (shift (-20)) = false ∧
    beats scale finalRows Row.n (shift 20) = true := by decide +kernel
#print axioms finalSizes
#print axioms sensitivity
#print axioms bothPossible
end Records
""")
Path('Records.lean').write_text('\n'.join(o))

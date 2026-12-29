import json, statistics as stats
from pathlib import Path
results=[]
for fname,offset in [('pilot',1701),('larger',1801)]:
    data=list(map(json.loads,Path(fname+'.jsonl').read_text().splitlines()))
    assert len(data)==18
    triples=[data[i:i+3] for i in range(0,18,3)]
    print(fname,'seed, mean active IDs, dense BPB, mask BPB, runtime BPB')
    for i,items in enumerate(triples):
        assert [x['arm'] for x in items]==['dense','mask','runtime']
        assert all(r['seed']==offset+i and r['mean_support']==items[0]['mean_support'] for r in items)
        print(offset+i,items[0]['mean_support'],*[round(r['bpb'],7) for r in items])
    m=[stats.mean(x['bpb'] for x in data[i::3]) for i in range(3)]
    print('means',m,'mean support',stats.mean(x['mean_support'] for x in data[::3]))
    print('gaps',m[1]-m[0],m[2]-m[0],m[2]-m[1])
    print('pairs worse than dense',[sum(t[i]['bpb']>t[0]['bpb'] for t in triples) for i in (1,2)])
    print('omitted mass at dense step 0 and 159 on first microbatch',*[stats.mean(x['check_'+k]['omitted_mass'] for x in data[::3]) for k in ('0','159')])
    print('max error',max(x[k][p] for x in data[::3] for k in ('check_0','check_159','control_0','control_159') for p in ('gap_error','gradient_error')))
    print('first lookup max error',max(x['lookup_error'] for x in data[2::3]))
    results.append(m[1]-m[0])
print('positive but smaller forecast:',0 < results[1] < results[0])

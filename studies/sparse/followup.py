"""Same three paths, larger union via larger batch, new seeds."""
from pathlib import Path
import sys, json
from pilot import trial,corpus,STEPS
data=corpus(sys.argv[1])
with Path('larger.jsonl').open('w') as out:
    for seed in range(1801,1807):
        runs=[trial(seed,arm,*data,STEPS,20) for arm in ('dense','mask','runtime')]
        assert abs(runs[1]['initial_loss']-runs[2]['initial_loss'])<1e-4
        for row in runs:
            print(json.dumps(row),file=out,flush=True)
            print(seed,row['arm'],row['bpb'],flush=True)

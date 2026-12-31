# Independent count-teacher training replication

## Result

Three fresh paired seeds completed 64 updates in each of three arms on the pinned d4 width-256 nanochat model on M4 Max MPS. Dense teacher-free heldout BPB was 2.53088782 for ordinary training, 2.52058144 for the normalized count teacher, and 2.54056777 for the shuffled-prefix control. Mean ordinary-minus-count improvement was **+0.01030638 BPB**, above the frozen +0.001 forecast. Per-seed ordinary-minus-count contrasts were +0.01073549, +0.01099649, and +0.00918717.

The control contrast was also large: shuffled-minus-count was +0.01992647, +0.02040002, and +0.01963250 BPB. The forecast had specified count-minus-shuffled at +0.0005, so its predicted sign was wrong. Observed count-minus-shuffled was −0.01998633 BPB. The result favors the correctly associated prefix rows over a permutation of the same smoothed row distributions, within this screen.

A paired document bootstrap using 20,000 resamples, shared document indices and the mean of the three seed-level BPB contrasts gave 95% intervals of [0.00972608, 0.01087388] for ordinary-minus-count and [0.01938332, 0.02058562] for shuffled-minus-count. The seed values are shown separately above; document resampling does not estimate training-seed variability beyond these three seeds.

The validation set contributed 66,624 valid next-token targets over 1,041 scored windows, exceeding the 65,536 target floor. The selected 256 training documents were unique. Validation source text had two duplicates, removed by the harness, and had no exact text overlap with training. The parent study's first 160 row-group-0 training documents and first 32 row-group-1 validation documents were excluded. No corpus or model weights were committed.

## Cost and scope

Recorded per-arm training and evaluation time was 6.55 seconds ordinary, 17.24 seconds count, and 15.45 seconds shuffled. The count arm took 2.63 times the ordinary arm's measured scope. Common count-table construction and initialization are outside per-arm timing; total run elapsed time, including preflight and common construction, was 58.48 seconds. The post-teardown MPS allocation reading of 327,164,416 bytes is not a peak-memory measurement. No time-to-quality result follows from this short fixed-update screen.

The training count table was built from the declared 256 training documents, with no validation text. The lookup key and label are adjacent tokens within the same document. Since the full training split's bigram counts are available to each training position, this is not an online table limited to past training examples. Other studies' exact document identifiers were not available for exclusion. Therefore this run does not establish strict online-causal counts or complete exclusion of every prior study document.

The preflight checked pinned GPT, optimizer, data-loader, tokenizer and shard hashes. The token-byte-table hash was recorded but did not have an independently frozen expected digest. Runtime target masses passed, and the fixture detected an invalid distribution and checked the ordinary no-op path. The Lean file proves an abstract prefix-key property; it does not certify the loader or numeric target construction. The prior was committed after initial plan, Lean and fixture work, although before the quantitative forecast and model comparisons, so the requested chronology was not fully met. See the raw evidence for the full per-window outcomes and fingerprints.

## Decision

The raw primary estimate was about ten times the forecast and positive on all three seeds. The shuffled contrast forecast missed its sign. The registered plan's full toy-adapter fixture, independently frozen token-byte digest, strict no-future-information condition, and complete other-study document exclusion were not established. The raw measurement is therefore preserved but the formal forecast score is inconclusive, not a hit. Another replication needs a different shard and those gates in place. Do not claim speed or time-to-quality improvement.

## Evidence

- [Frozen plan](../plans/count-teacher-independent-replication.json)
- [Prior and forecast](../predictions/count-teacher-independent-replication/forecast.json)
- [Scored forecast result](../predictions/count-teacher-independent-replication/result.json)
- [Compact study evidence](../studies/count-teacher-independent-replication/evidence.json)
- [Raw paired evidence](../studies/count-teacher-independent-replication/evidence.json)
- [Count model and limitations](../models/count-teacher-prefix-counts.md)
- [Lean statements](../studies/count-teacher-independent-replication/CountTeacherReplication.lean)
- [Retrospective](../retrospectives/count-teacher-independent-replication.md)

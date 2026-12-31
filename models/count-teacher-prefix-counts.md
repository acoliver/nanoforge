# Prefix-count teacher model and evidence boundary

## Definition used in the run

For each training document, count adjacent pairs `(p, y)` without crossing its boundary. The teacher lookup key at a position is the preceding token `p = x[t-1]`; the supervised label is `y = x[t]`. The table is built from training documents only. With vocabulary size `V`, row counts `c(p,y)`, and additive smoothing `α = 0.5`,

`q(y | p) = (c(p,y) + α) / (Σ_z c(p,z) + αV)`.

The training target is `0.5 one_hot(y) + 0.5 q(·|p)`. Evaluation uses only the trained model's ordinary dense cross-entropy. The shuffled control permutes lookup keys while retaining the stored rows, so each row keeps its mass, smoothing and vocabulary coverage.

`studies/count-teacher-independent-replication/CountTeacherReplication.lean#prefixKey_causal` checks an abstract prefix-key fact: two streams equal through position `t` produce the same lookup key at `t`. It does not prove the data loader's token alignment, the numeric normalization, training gradients, or a BPB effect. `smoothing_mass` records the numerator mass expression, not a normalized-probability theorem. Runtime target sums were checked by the Python harness.

## Measured boundary

The run used a pinned four-layer width-256 nanochat model, three fresh seeds, 64 updates per arm, and 66,624 valid heldout targets over 1,041 scored windows. The heldout documents came from ClimbMix shard `shard_00000.parquet`, row-groups 3 onward. Counts used 256 unique training documents from row-group 0 rows 160–319 and row-group 2 rows 0–95. Exact duplicate checks found no training duplicates and no train/validation overlap. The validation set had two duplicate source texts, removed by the harness. The parent's row-group-0 first 160 training documents and row-group-1 first 32 heldout documents were excluded.

The count table uses the complete declared training split. Its lookup is prefix-indexed and contains no validation text, but it is not an online count table restricted to pairs observed before each individual training example. Results therefore do not establish a strict online/no-future-training-label implementation.

## Interpretation limits

All three fresh seeds favored the count teacher over ordinary training on this heldout sample. The shuffled rows scored worse than both. That supports the value of the prefix-to-row association in this small screen, while the shuffled contrast's frozen quantitative forecast had the wrong sign. The former parent seed and this run share a shard, so this is not an independent-source replication.

The count arm took 17.24 seconds versus 6.55 seconds for ordinary and 15.45 seconds for shuffled, per arm's recorded training/evaluation scope. Count-table construction and common initialization are not allocated to individual arms. Total run elapsed time was 58.48 seconds. The recorded 327,164,416-byte MPS allocation was read after model teardown, not a peak measurement. None of these times establishes time-to-quality.

See [the report](../reports/count-teacher-independent-replication.md), [raw evidence](../studies/count-teacher-independent-replication/evidence.json), [frozen forecast](../predictions/count-teacher-independent-replication/forecast.json), and [retrospective](../retrospectives/count-teacher-independent-replication.md).

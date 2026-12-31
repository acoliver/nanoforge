# Count-mass dilution screen

The [frozen plan](../plans/count-teacher-mass-dilution.json) compared ordinary training, per-class add-0.5, single-total-0.5, and a continuation-ID permutation. One Forge launch ran seeds 76031-76033 for 64 updates per arm on Apple MPS. Only shard_00001 row-group 29 supplied documents. Training used 128 unique documents and heldout used 256 unique documents with disjoint exact-text hashes. Each arm had the same initialization and training windows per seed. Heldout scoring removed the teacher and omitted zero-byte special labels from BPB.

Observed BPB by seed:

| Seed | Ordinary | Per-class add-0.5 | Single total 0.5 | Permuted |
|---|---:|---:|---:|---:|
| 76031 | 2.695786 | 2.706016 | 2.682913 | 2.706299 |
| 76032 | 2.697810 | 2.706744 | 2.685043 | 2.707022 |
| 76033 | 2.696770 | 2.706958 | 2.684828 | 2.707240 |

Mean paired permuted-minus-single was +0.022592 BPB; ordinary-minus-single was +0.012527; per-class-minus-single was +0.022311. The single-total arm beat each comparator in all three seeds. The point exceeds the frozen +0.0002 gate. These are raw screen contrasts, not a verified conditional effect.

Each seed logged 8,192 pair observations and 3,182 distinct prefixes. The raw distinct-prefix fraction was 38.84%; its complement, 61.16%, is not an estimate of heldout unseen-prefix rate. The table does not record heldout prefix coverage or a causal count-versus-unigram log-score. The old smoothing mass was 16,384, yielding a global empirical share of one third; the new rule added 0.5 total, yielding 0.999939 global empirical share after the full count budget.

The study harness did not perform the planned paired-document bootstrap or causal-vs-unigram check. Forge's adapter accepted the JSON, but that does not repair the omitted analyses. The numeric authorization gate is therefore **not established**. Do not authorize a follow-up conditional study from this result. No second measurement was run. See the [retrospective](../retrospectives/count-teacher-mass-dilution.md) for the implementation gap and next step.

[Lean bound](../studies/count-mass/CountMass.lean) · [model](../models/count-teacher-mass-dilution.md) · [raw observations](../studies/count-teacher-mass-dilution/evidence.json)

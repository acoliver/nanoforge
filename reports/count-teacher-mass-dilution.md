# Count-mass dilution screen

The [frozen plan](../plans/count-teacher-mass-dilution.json) compared ordinary training, per-class add-0.5, single-total-0.5, and a continuation-ID permutation. One Forge launch ran seeds 76031-76033 for 64 updates per arm on Apple MPS. Only shard_00001 row-group 29 supplied documents. Training used 128 unique documents and heldout used 256 unique documents with disjoint exact-text hashes. Each arm had the same initialization and training windows per seed. Heldout scoring removed the teacher and excluded zero-byte special labels from BPB.

| Seed | Ordinary BPB | Per-class add-0.5 | Single-total 0.5 | Permuted |
|---|---:|---:|---:|---:|
| 76031 | 2.695786 | 2.706016 | 2.682913 | 2.706299 |
| 76032 | 2.697810 | 2.706744 | 2.685043 | 2.707022 |
| 76033 | 2.696770 | 2.706958 | 2.684828 | 2.707240 |

Mean permuted-minus-single was +0.022592 BPB; ordinary-minus-single was +0.012527; per-class-minus-single was +0.022311. All three contrasts favored single-total in every seed. The 2,000-draw paired document bootstrap gave permuted-minus-single 95% interval [+0.020509, +0.024609] BPB. This passes the frozen +0.0002 primary point gate and has a lower endpoint above zero.

Each seed accumulated 8,192 pair observations and 3,182 distinct prefixes. The 38.84% training distinct-prefix fraction is not heldout novelty. On 16,384 heldout token targets, 32.78% had unseen prefixes and 84.05% had a continuation not observed under that prefix. A post-hoc teacher-score diagnostic compared causal train-only count distributions with a train-only unigram. For single-total smoothing, conditional q scored 15.690 bits/token versus 15.470 for unigram, a -0.220 bits/token unigram-minus-conditional contrast. Add-0.5-per-class scored 14.558 versus 12.073, a -2.485 contrast. These values do not support the conditional teacher over the simpler unigram.

**Decision gate:** the primary trained-model contrast passes, but the conditional teacher must also beat unigram on heldout score. It does not. Do not authorize a conditional study. The model BPB difference cannot be attributed to conditional contribution rather than target concentration or another training effect. The frozen prior, proof, and single adapter run are preserved; no second run occurred.

The [diagnostics](../studies/count-teacher-mass-dilution/diagnostics.json) record bootstrap, novelty, unseen rates, log scores and the numeric gate. See the [retrospective](../retrospectives/count-teacher-mass-dilution.md).

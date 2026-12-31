# Model: past-only count-teacher child

**Claim and regime:** The frozen claim predicted that an online conditional count teacher would improve teacher-free heldout BPB over ordinary training and a continuation-ID permutation control. It specified three paired seeds, three arms, 64 updates per arm, and 1,024 heldout documents on the pinned d4 width-256 MPS setup.

**Definition:** For each training batch, count adjacent token pairs only after that batch's optimizer step. Later batch targets use the accumulated prefix-to-continuation counts with additive 0.5 smoothing, mixed equally with the one-hot label. The ordinary arm uses dense cross-entropy. The permutation arm applies a frozen vocabulary bijection to continuation columns. Evaluation uses dense model-only cross-entropy and token-byte denominators, with no teacher.

**Formal source:** [Counts.lean#no_training_implication](../studies/scale/Counts.lean#no_training_implication) is an exact binary counterexample to a general inference from offline scoring improvement to optimizer-trajectory improvement. It does not model the neural run or predict its outcome.

**Forecast and observation:** The frozen +0.005 BPB point forecast was transported from the empirical offline scoring prior. The single real launch stopped before model initialization because the frozen token-byte table contains nine zero-byte entries for token IDs 32759 through 32767. No BPB or arm contrast was observed. The score is inconclusive, not zero.

**Boundary:** The frozen implementation's positive-byte validation was not covered by a special-token fixture. The synthetic adapter pilot passed but did not test the real tokenizer byte table. A corrected protocol needs its own child study and forecast; this study must not be rerun.

**Evidence chain:** [plan](../plans/count-teacher-past-only-child.json) · [forecast](../predictions/count-teacher-past-only-child/forecast.json) · [result](../predictions/count-teacher-past-only-child/result.json) · [evidence](../studies/count-teacher-past-only-child/evidence.json) · [report](../reports/count-teacher-past-only-child.md) · [retrospective](../retrospectives/count-teacher-past-only-child.md)

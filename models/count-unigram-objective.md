# Model: online unigram objective screen

**Claim and regime:** On the frozen d4 width-256, three-seed, 64-update screen, an online past-only unigram mixture improved teacher-free heldout BPB over ordinary CE by a mean +0.028500469601136984 BPB.

**Definition:** For continuation counts `c(v)` from completed earlier training batches, `q(v) = (c(v) + 0.5/V) / (sum_u c(u) + 0.5)`. The training target is `0.5 * one_hot(y) + 0.5 * q`. For conditional counts, `q(v|p) = (c(p,v) + 0.5/V) / (sum_u c(p,u) + 0.5)`. Each target is formed before the current optimizer update; counts update after the step.

**Assumptions and controls:** Arms use same per-seed initialization, ordered windows, optimizer and update count. Heldout scoring uses ordinary teacher-free model BPB with zero-byte tokens excluded through the validator. The permutation is one fixed bijection on continuation IDs with special IDs fixed; permuting q values preserves its row multiset. Normalization and helper behavior are unit-tested. The study evidence does not retain realized permutation metadata or a preflight transcript.

**Prediction and observation:** The frozen +0.006 BPB forecast was exceeded by the measured +0.028500469601136984. Per-seed contrasts were +0.02939174, +0.02738704 and +0.02872262; paired-document 95% interval [+0.02658432,+0.03051264]. This interval does not estimate seed-population uncertainty.

**Boundary:** One model size, one training selector, one heldout selector, three seeds and 64 updates. No convergence, scale, conditional-count promotion, or time-to-quality claim follows. Measured arm costs are descriptive only.

**Evidence chain:** [plan](../plans/count-unigram-objective.json) · [forecast](../predictions/count-unigram-objective/forecast.json) · [raw evidence](../studies/count-unigram-objective/evidence.json) · [outcome](../outcomes/count-unigram-objective.json) · [report](../reports/count-unigram-objective.md) · [retrospective](../retrospectives/count-unigram-objective.md)

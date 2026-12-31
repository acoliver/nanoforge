# Model: online conditional-count teacher on fresh shard data

**Claim and regime:** On pinned d4 width 256, seeds 713044-713046 and 64 equal-budget updates, the mean teacher-free heldout ordinary-minus-count BPB is below -0.005 on training shard 00001 row-group 20 and validation shard 06542 row-group 82.

**Definition:** For prefix token `p`, prior completed-batch counts define `q(y|p) = (c(p,y) + 0.5) / (sum_y c(p,y) + 0.5V)`, with a uniform row when the prefix is unseen. The count target is `0.5 onehot(y) + 0.5 q`; the ordinary arm uses next-token cross-entropy. Count state resets by seed and changes only after each optimizer step. Evaluation uses model-only BPB with zero-byte special labels omitted from bits and bytes.

**Assumptions:** Each arm begins from a copied seed initialization and uses the same selected training windows, optimizer and update count. Training and validation text are excluded by exact-text hashes against one another and registered prior count-study data. The teacher is absent during validation.

**Formal source:** [No training implication](../studies/scale/Counts.lean#no_training_implication) shows that offline count scoring does not entail a training improvement. It does not predict the observed sign or magnitude.

**Prediction:** The frozen primary statistic was mean paired ordinary-minus-count BPB, forecast -0.01043226092 with threshold -0.005 and expected side below. The measured mean was -0.01192806764. See the [forecast](../predictions/count-teacher-online-shard1-child/forecast.json), [evidence](../studies/count-teacher-online-shard1-child/evidence.json), and [outcome](../outcomes/count-teacher-online-shard1-child.json).

**Boundary or counterexample:** This is a 3-seed, 64-update d4 screen. It does not establish convergence, time-to-quality, performance on other shards or seed-population precision. Its empirical direction is not a theorem.

**Evidence chain:** [plan](../plans/count-teacher-online-shard1-child.json) · [preflight](../studies/count-teacher-online-shard1-child/preflight.json) · [forecast](../predictions/count-teacher-online-shard1-child/forecast.json) · [result](../predictions/count-teacher-online-shard1-child/result.json) · [outcome](../outcomes/count-teacher-online-shard1-child.json) · [report](../reports/count-teacher-online-shard1-child.md) · [retrospective](../retrospectives/count-teacher-online-shard1-child.md)

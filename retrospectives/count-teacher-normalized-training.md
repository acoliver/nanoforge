# Count-teacher screen retrospective

The frozen +0.001 BPB forecast was directionally correct. The measured +0.00710309 BPB is 0.00610309 above the point forecast and 0.00185309 above the 0.00525 transported prior. The score is a threshold hit; the research decision remains replicate because this is one short paired run.

The normalization, exact ordinary-path bypass and deliberately invalid-distribution controls all passed. Both models began from copied initialization and consumed matching windows. This makes the local pair useful evidence for the treatment contrast, but not a statistical estimate: one seed and eight heldout windows cannot characterize variability. The two parquet row groups share a shard, so document separation does not establish distributional independence.

The forecast correctly discounted the scoring prior, but the positive result is larger than predicted. A possible explanation is that prefix counts supply useful local conditional targets during optimization. This is not identified by the run: the candidate also changes target entropy and gradient magnitudes, and only the final pooled BPB was measured. `Counts.lean#no_training_implication` still rules out treating scoring gains as a general training consequence; it neither explains this observation nor predicts its size.

Next decision: a new child study should use fresh paired seeds, fixed source and count construction, a separately sampled heldout set, and a matched target-entropy or shuffled-prefix control. Keep teacher-free dense evaluation. Measure time and quality separately before making a time-to-quality claim. Do not tune this observed protocol or reuse this heldout sample as untouched evidence.

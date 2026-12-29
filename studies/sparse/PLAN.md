# Frozen comparison design

The d22, d14 and d24 numbers were already public and known. They are audit inputs only. This plan precedes the new CPU runs. It is local, not independently timestamped.

Compare the May 19 TeddyAndres fork against itself with sparse mode disabled. Hold vocabulary, initialization, batch order, sequence length, effective learning rates, update count and scoring text fixed. Use the native two-layer model, width 64, sequence 64, two microbatches of four sequences each. Use a 1,024-entry reversible character plus frequent-pair tokenizer fitted on the first 90% of Tiny Shakespeare. Hold out the remaining suffix. Evaluate every arm with a full head on the same suffix. No CORE data. Six paired seeds 1701 through 1706, 160 updates each. Report all outcomes. No hyperparameter selection or extension based on results.

1. Dense training with the ordinary optimizer.
2. Restricted softmax over the union of input and label IDs in that update, all parameters resident with the ordinary optimizer.
3. Same restriction, using the fork's fixed-capacity CPU sparse runtime and event-based vocabulary updates. Pass explicit effective rates so the AdamW width multiplier does not confound comparisons.

Predictions fixed before running the comparison. On a common checkpoint the sparse loss is lower by minus log retained probability, the absolute summed change of the loss gradient with respect to final logits is twice omitted mass per position (before averaging), and keeping every class removes both effects. For identical inputs, the active row lookup and dense lookup should agree before output masking. Tolerance 0.0001 in float32. Compare the two restricted arms before their first update. Verify a full-support control. If checks fail, investigate the implementation before interpretation.

Exploratory learning prediction, external to the proof. Because the union is strongly restricted and determined by the training examples, expect worse dense validation BPB for the mask-only arm than dense at the final step. Require agreement in at least five pairs to call it a consistent direction in this pilot. Calculate the runtime arm separately. No speed prediction on CPU. No claim that the same result holds at d22. A different direction or mixed evidence stays in the report.

# Online count-teacher fresh-block comparison

The forecast transported the predecessor's raw ordinary-minus-count BPB of -0.01043226511 unchanged. The frozen threshold was -0.005 with expected side below. The corrected measurement was -0.01043226092, a hit. The parent was unscored because its stdout included diagnostics outside Forge's exact schema.

All three fresh seeds completed 64 updates in each arm, followed by teacher-free evaluation on the same 1,024 documents. Ordinary, count and continuation-column-permuted pooled BPB were 2.64018424, 2.65061650 and 2.65087759. Every ordinary-minus-count seed contrast was negative. The paired document bootstrap used common document identities across arms and pooled seed bits and bytes. Its interval describes document resampling, not seed-population uncertainty.

The synthetic preflight ran all three arms, evaluation, the output writer and adapter emitter, then passed stdout to Forge's actual parser. Metadata controls checked exact frozen hashes, shared split locator configuration, the selected document hashes, zero-byte special IDs and mixed-label masking. Nine special labels were omitted from both BPB bits and bytes. See the [preflight](../studies/count-teacher-special-byte-valid-child/preflight.json), [evidence](../studies/count-teacher-special-byte-valid-child/evidence.json), and [result](../outcomes/count-teacher-special-byte-valid-child.json).

The Lean counterexample in [Counts.lean](../scale/Counts.lean#no_training_implication) shows that offline score gains do not entail a training benefit. It permits a sign reversal but does not sharpen this numeric forecast. The observed result supports stopping this d4 teacher variant. It does not establish convergence behavior or time-to-quality at another scale.

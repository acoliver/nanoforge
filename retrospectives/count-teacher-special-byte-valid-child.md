# Retrospective: count-teacher valid child

**Erratum:** The apparent score hit is excluded from predictive credit. This child replayed the prior invalid-measurement with the same seeds, split, hashes and reported measurements. It is descriptive evidence only; see [the replay erratum](../reports/count-teacher-replay-erratum.md). Frozen records are intact.

The forecast transported the predecessor's raw -0.01043226511 ordinary-minus-count BPB into the corrected child without adjustment. The measured mean was -0.01043226092, within 4.2e-9 BPB of that prior. The frozen result marked the point estimate as passing the -0.005 threshold, but the audit exclusion removes it from prospective accuracy because seeds, split and published measurements were replayed. The three reused seed contrasts were all negative. This remains descriptive evidence, not an independent replication.

The theorem did not sharpen the forecast. `no_training_implication` shows that an offline count-scoring result does not entail a training benefit and allows sign reversal. It explains why a positive training result was not guaranteed, but provides no numerical estimate. The observed ordinary advantage is empirical for this specific d4 screen.

The earlier invalid stdout arose because diagnostics were emitted beside the Forge adapter object. The corrected writer saves diagnostics in evidence and emits only the parser's exact schema. The preflight exercised the complete synthetic three-arm adapter and output writer, then called the actual Forge parser. It also used shared row-group configuration for selection and evidence, checked the exact frozen digests and split hashes, and verified mixed zero-byte masking. No reserved model training occurred before the forecast commit.

The count and permuted arms were slower than ordinary by about 6.0% and 6.8% in accumulated arm time. The quality loss and added cost both argue against continuing this implementation under the same budget. Document-bootstrap intervals are precise for the sampled documents, but three seeds do not support a precise population claim. Do not use this as a time-to-quality or scale result.

Next decision: stop this d4 variant. Reopen only for a changed mechanism with a fresh child and a prospective reason to expect both a quality correction and charged overhead reduction.

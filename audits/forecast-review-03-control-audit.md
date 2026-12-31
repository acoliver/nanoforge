# Forecast review 03 control and credit audit

This audit preserves the frozen forecasts, result JSON, raw evidence, and measurements. It uses the existing additive exclusion manifest to distinguish a historical threshold comparison from protocol-eligible predictive credit. The source records and exclusion reasons are listed in [predictive exclusions](predictive-exclusions.json).

## Review-03 cohort

The review ledger contains three result IDs: `neighbor-fit-update256-frozen-head`, `neighbor-fit-update256-fp64-child`, and `count-unigram-objective`. The current Forge score records two unscored/inconclusive neighbor attempts and one historical numerical threshold hit for unigram. After adding the unigram control exclusion, **historical threshold hits: 1; unscored records: 2; protocol-eligible scored records: 0; protocol-eligible forecast credits: 0**. The unigram value remains +0.028500469601136984 BPB across three seeds against a frozen +0.006 BPB point forecast. It is descriptive evidence only, not adoption, population generalization, or time-to-quality evidence.

The unigram exclusion follows from the committed plan and adapter, not from the favorable result. The so-called zero-weight bypass fixture calculates two separate CE losses and compares their updates; it does not run the production `train_arm` bypass. The declared controls were not all retained or demonstrated in the evidence. Production runs arms in a fixed order. The ordinary arm still constructs and updates teacher count state. The evidence labels training as all eligible unique documents, but the adapter selects `train_tokens[:128]`; the actual selector is the first 128 eligible documents in row order. These limitations do not revise the recorded model BPBs.

[Post-hoc production-path tests](../tools/test_count_unigram_production_controls.py) now exercise `train_arm` on tiny synthetic CPU inputs. They check ordinary versus zero-weight gradients, parameters and full AdamW state over multiple updates; a nonzero teacher divergence; count chronology and document boundaries; a mixed-path single-total permutation reference; and input validation. These tests verify local function behavior only. They do not revalidate the recorded data, device, run ordering, controls, forecast or measurements, and restore no predictive credit.

## Mass-dilution record

Mass dilution is a separate earlier result, not a fourth review-03 cohort record. Forge records its +0.0225920323 BPB contrast as a historical numerical threshold hit. The forecast's identity interpretation is ineligible because the measured permutation was generated from the old per-class smoothing rule, not the forecast's single-total rule. **Historical numerical hits: 1; protocol-eligible continuation-identity credit: 0.** The independent heldout teacher-score diagnostic remains unfavorable to conditional counts, with single-total q 0.220 bits/token worse than train-only unigram. Neither the BPB result nor that diagnostic supports a conditional-teacher promotion claim.

## Neighbor and readout boundaries

Both update-256 forecasts were -0.005 BPB against a +0.005 BPB threshold, and both are unscored. The frozen-head attempt stopped at normalization before probabilities; the FP64 child timed out without measurement, and the receipt cannot establish whether group 44 was read. Groups 47, 52, 53, and 44 must therefore be treated as possibly seen, not as fresh selectors. Do not retry those children or infer a BPB result. The update-160 checkpoint is a separate attempt: its registered data was accessed before gradient-bearing tensor conversion failed, and no heldout BPB was produced.

The synthetic folded-readout fixture has no credit for real Q2 parity. The real readout remains awaiting independent verification of the exact fitted artifacts and stored arrays. No benchmark or forecast credit follows from fixture parity.

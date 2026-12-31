# Count-teacher training screen

## Result

The frozen d4 MPS pair completed 64 updates per arm. Model-only heldout BPB was 2.53186745 for ordinary dense training and 2.52476436 for the normalized prefix-count teacher, a paired difference of +0.00710309 BPB (ordinary minus teacher). This exceeds the frozen +0.001 point forecast and the zero threshold. The research decision is to replicate, not to promote a quality or speed claim.

Both arms used seed 713021, copied identical initial weights, the same deterministic token windows and AdamW settings. The teacher was the half one-hot/half normalized additive-0.5 conditional distribution indexed by the immediately preceding training token. Evaluation used dense model cross-entropy only. The first eight sampled windows of heldout parquet row-group 1 contributed 2,477 token-bytes in each arm. The raw compact evidence records all fingerprints and controls.

Generated controls passed with zero normalization and bypass error; the deliberately doubled distribution was detected as invalid. The run used the local ClimbMix shard and existing tokenizer without downloads. No data or weights were added to Git.

## Interpretation

The observed direction agrees with the frozen forecast. Its magnitude is about seven times the +0.001 point forecast and 1.35 times the transported 0.00525 offline midpoint. This is one small model, one seed and one heldout sample from the same local shard. It cannot establish repeatability, time-to-quality, end-to-end improvement, or transfer to other prefixes. `Counts.lean#no_training_implication` remains relevant: a scorer improvement does not imply a training gain, and unseen continuations can reverse the sign.

## Evidence chain

- [Frozen plan](../plans/count-teacher-normalized-training.json)
- [Prior and pre-measurement forecast](../predictions/count-teacher-normalized-training/forecast.json)
- [Compact raw evidence](../studies/count-teacher-normalized-training/evidence.json)
- [Formal counterexample](../studies/scale/Counts.lean#no_training_implication)
- [Retrospective](../retrospectives/count-teacher-normalized-training.md)

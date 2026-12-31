# Retrospective: neighbor-fit update-160

## Observation

The frozen expected-side forecast was not tested. One Forge launch failed during calibration before producing a model probability or BPB value. The traceback identifies a real implementation defect: the calibration path ran with autograd enabled and attempted `.numpy()` on a gradient-tracking tensor. The registered data digests matched, and both calibration and reserved heldout text were accessed before the error. The heldout model was not scored. The quantitative result is unavailable, not zero.

## Forecast assessment

No hit or miss is justified. The pre-launch synthetic checks covered normalized rows, simplex sums, an invalid-mass rejection, and convex probability mixing. The Lean proof covered mass preservation under a convex mixture. Neither control exercised inference-mode tensor conversion, so they did not catch this path failure. The forecast remains unscored and unchanged.

## Decision

Mark this child inconclusive and do not retry it. The registered row group has been consumed. The adapter's gradient-mode defect is understood, but patching and rerunning would violate the one-shot holdout rule. A new child would need a new untouched holdout, an inference-mode regression test through the actual scorer, and new fingerprints. Keep all training and runtime claims out of scope.

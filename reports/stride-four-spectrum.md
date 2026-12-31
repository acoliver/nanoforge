# Stride-four centered-spectrum experiment

**Claim and frozen forecast:** The [frozen plan](../plans/stride-four-spectrum.json) predicted a rank-32 versus rank-48 normalized squared reconstruction-error gap of 0.1111111111111111 on a declared synthetic width-384 spectrum, above the 0.05 threshold. See the [forecast record](../predictions/stride-four-spectrum/forecast.json).

**Regime and controls:** One deterministic Python standard-library target with 144 complete groups, four positions per group, and width 384. It contains 256 singular values of 1 and 128 of 0.5. A separate seed 990731 pilot passed before freeze. In the frozen run, the deliberately incorrect 9r control was asserted to produce zero residual. At width 384, 9r=288, so that cap leaves 96 modes and cannot have zero residual.

**Result:** The bounded runner launched once and stopped with exit status 2 and `controls_valid=false`. Stdout retained a raw gap of 0.1111111111111111 fraction, but the frozen protocol suppresses numeric scoring after any failed control. The full compact record is [here](../studies/stride-four-spectrum/measurement.json). The [outcome](../outcomes/stride-four-spectrum.json) is `inconclusive`, not a forecast hit.

**Decision:** Do not retry or alter the frozen plan. The failed control was a design mistake in the expected output, not evidence against the rank calculation. Keep the raw output for audit, unscored.

**Limits:** No natural checkpoint or model fit was used. No trained decoder reconstruction, end-to-end output error, quality, timing, or speed was measured. Lean verifies only the energy arithmetic for the stipulated spectrum, not the centered decoder ceiling or any claim about real weights. See the separate [model page](../models/stride-four-centered-spectrum.md).

**Next:** Check whether a suitable width-384 checkpoint is already available before proposing a new child. A future control must assert the nonzero value of the deliberately incorrect 9r residual at the chosen width. Any new target and test need a new prospective freeze.

**Retrospective:** [Forecast and control review](../retrospectives/stride-four-spectrum.md).

# Model: synthetic centered-spectrum reconstruction

**Claim and regime:** For the stipulated 384-wide target spectrum, retaining 256 modes leaves 1/9 of total squared energy; retaining all 384 leaves zero. This is a designed target, not a checkpoint prediction.

**Definition:** The spectrum has 256 singular values equal to 1 and 128 equal to 1/2. Total squared energy is 256 + 128(1/2)^2 = 288. The rank-256 tail has energy 128(1/2)^2 = 32, so the normalized tail is 32/288 = 1/9. The rank-384 tail is zero.

**Assumptions:** The target is exactly the stipulated spectrum. Its vectors are orthogonal group-centered contrasts. The rank-32 and rank-48 links use the derived centered decoder ceilings 8r = 256 and 384. That decoder ceiling derivation is in [the method note](../docs/method.md#5-a-lower-bound-that-can-be-calculated-before-training-a-new-model), not in the Lean source. The Lean theorem checks only scaled finite energy arithmetic for the defined spectrum.

**Formal source:** [`rank32_fraction_is_one_ninth`](../studies/stride-four-spectrum/StrideSpectrum.lean#L21), which states the conditional scaled-energy identity. It does not prove the decoder rank bound, that the decoder attains a truncated-SVD optimum, or that a natural target has this spectrum.

**Prediction:** The frozen forecast predicted a normalized rank-32 minus rank-48 residual gap of 0.1111111111111111, above 0.05. The one run printed that raw value, but the deliberately incorrect 9r control failed, so the value is not scored and cannot support a valid reconstruction result.

**Boundary or counterexample:** In the 9-wide pilot, 9r reached full width and the incorrect implementation had zero residual. At the frozen width 384, 9r = 288 is below full width, so expecting zero was incorrect. The frozen stop rule properly marked the run inconclusive.

**Evidence chain:** [plan](../plans/stride-four-spectrum.json) · [prior](../predictions/stride-four-spectrum/prior.json) · [forecast](../predictions/stride-four-spectrum/forecast.json) · [raw runner output](../studies/stride-four-spectrum/measurement.json) · [outcome](../outcomes/stride-four-spectrum.json) · [report](../reports/stride-four-spectrum.md) · [retrospective](../retrospectives/stride-four-spectrum.md).

**Scope:** No natural checkpoint, trained decoder, post-normalization output, held-out language data, quality, runtime, or speed was measured. A theorem on this synthetic spectrum is not evidence that the rank difference has practical value.

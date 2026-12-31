# Readout folded-path forecast review

## Forecast and observation

The frozen point forecast was zero maximum absolute correction-logit error for direct versus folded nested scoring. The fixture observed 0.0. The frozen threshold was 0.0002. Static direct versus cache was also exactly 0.0 for correction and NLL arrays. The invalid local-major ordering produced 0.5045216977596283 maximum logit difference, and every error-path and all-bucket control passed.

## Scope

The forecast was accurate for the deterministic fixture. It covered 64 rows, 50,304 vocabulary entries, 32 remote and 8 local projected features, float32 raw/final score paths, float64 standardized projections and coefficients, nine buckets, and full-vocabulary NLL. It did not use fitted N08 coefficients or stored loss rows. There is no prospective credit for real readout parity.

## Decision

Q2 remains inconclusive. Source and data needed to reconstruct the original calibration are present, but matched fitted transforms and head arrays were not. The next permitted comparison needs a separate frozen plan and exact replay of the 1,024 calibration IDs, with no backbone training and no new documents. It must freeze and preserve PCA means/scales/bases, signs and ordering, nested and static coefficients, intercepts and penalties before scoring the exact stored rows. Compare direct and folded outputs, then compare against archived NLL arrays. Do not benchmark before these gates pass.

No rank sweep, training or timing was performed. Product counts are not measured speed.

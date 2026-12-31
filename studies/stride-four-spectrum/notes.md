# Frozen spectrum execution notes

The pre-freeze adapter pilot used a separate nine-wide toy and passed. It made the incorrect 9r cap reach the full toy width. The frozen width-384 run used the same asserted-zero control, but 9 × 32 = 288 is not the full width. The incorrect cap therefore retains fewer than all 384 modes. Its nonzero residual caused `controls_valid: false` and the bounded runner stopped the queue.

The runner stdout contains a gap of 0.1111111111111111. The frozen protocol explicitly suppresses scoring when a control fails, so that value is retained as raw output and is not treated as a valid forecast hit. No retry or replacement run was made. See [the measurement record](measurement.json), [plan](../../plans/stride-four-spectrum.json), [forecast](../../predictions/stride-four-spectrum/forecast.json), and [report](../../reports/stride-four-spectrum.md).

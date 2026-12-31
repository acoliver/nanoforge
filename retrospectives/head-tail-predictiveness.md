# Retrospective: head-tail durability was directionally right, not predictive in magnitude

## What the model claimed

The fresh module-map study forecast a maximum normalized gate ratio of 1.25, just above the 1.0 failure boundary. It was grounded in one earlier valid reused-seed miss (ratio 1.551210880279541 at update 4), not in the Lean witness. The [frozen plan](../plans/head-tail-fresh-module-map.json) explicitly scoped the test to synthetic CPU FP32, and kept profiling behind a durability pass.

The earliest fresh child did not test that claim. Its real-model pre-comparison control failed with `KeyError: 0` against the pinned string-keyed `ModuleDict`, and recorded zero reserved-seed rows. That attempt is invalid and inconclusive. The corrected child then passed controls on throwaway seed 990731. Its pilot stopped on an update-4 parameter miss, but it was harness validation and contributed no prospective score. The [committed fresh comparison](../reports/head-tail-fresh-module-map.md) stopped at seed 5111/tile 64/update 1 with parameter ratio 11.440173257142305 and second-input-logit ratio 2.399042248725891. No other reserved seed, later update, or tile arm ran.

## Scorecard accuracy, with limits

At the first recorded scoring of the fresh module-map result, forge reported `before-error=9.88896` and `after-error=10.1902`, with `no-change=false`. The absolute forecast error increased by about 0.30124 ratio units. The observed 11.44017 was about 9.15 times the point forecast 1.25. Thus the threshold-side prediction was a hit, but the magnitude was badly underpredicted. `forge score` also currently reports the optimizer-sensitivity result with before/after error both 9.86908e-05 and `no-change=true`: 1.93715e-6 against a 0.0002 below-threshold forecast. This is a different one-update, one-tensor question, not a counterexample to the fresh durability claim. Four invalid attempts are excluded, and the failed `head-tail-fresh` control has no numerical comparison.

These are extremely small samples. One valid fresh seed and one reached checkpoint do not estimate a distribution, calibration curve, or failure rate. The huge observed ratio is one first-miss value, not a multi-seed mean. The forecast error worsened because the prediction got the direction across the threshold right but did not anticipate the early parameter drift's size.

## Why magnitude was not predictive

**Observed:** The first miss was a parameter tensor at update 1; CE, gradient, optimizer-state tensor and clocks remained inside their stated gates, while second-input logits also failed. The prior's valid miss was at update 4 and had a much smaller ratio. The pilot had another miss at update 4 but on different, nonreserved data. These are not matched outcomes for estimating a growth curve.

**Plausible but unproven:** Finite-precision reduction differences may have changed a gradient in a way that the adaptive optimizer translated into a larger parameter delta. The current result does not isolate reduction order, epsilon normalization, moment state, scale, or their interaction. It does not support a causal statement about any one mechanism. The forecast reused a single historical first-miss ratio as an empirical prior despite the target being a maximum over multiple categories and possible checkpoints. A first-miss rule also makes the observed endpoint depend on the earliest category to cross, so it cannot be treated as a fixed-update magnitude forecast.

**Formal scope:** Lean establishes ordered full-support objective identity under abstract operations and includes a scalar epsilon-sensitive normalized-direction witness. The theorem does not model floating-point reductions; the scalar witness does not model this network, optimizer trajectory, tensor dimensions, or seed distribution. Neither proves a failure mechanism or bounds magnitude. See the [mathematical model index](../models/README.md) and [model trust boundary](../docs/model.md).

## Alternatives and improvements

A simpler position-chunked loss remains a relevant alternative to vocabulary tiling. Even a successful numerical durability comparison would not establish a memory win or justify extra compute. The existing [frozen plan](../plans/head-tail-fresh-module-map.json) correctly defers timing and quality. The next performance question should first identify whether logits, gradients, or optimizer buffers dominate, then compare dense training with the best fitting dense baseline and a position-chunked loss while charging recomputation, optimizer work, copies, and synchronization.

For prediction quality, the next protocol should not infer magnitude from one prior miss. Before measuring, define separate outcomes: threshold-crossing probability by checkpoint, first failing category, and conditional ratio given a miss. Freeze a distributional forecast or bounded range using only comparable valid evidence, with a clear policy for the first-miss censoring. Do not fit those quantities from the same seed used to test them. A new child should use unused seeds and stop at the preregistered rule. Keep a scalar toy witness as a mechanism illustration, not a numeric prior.

The process can improve sooner by making shape and module lookup checks part of preflight before the forecast is frozen, testing the exact output path in a throwaway pilot, and making report structure capture the source evidence, no-run cases, and observation boundaries. The ModuleDict failure was a test-harness defect, not model evidence. The later output-path mismatch was handled by moving the generated bytes without rerunning or editing the measurement; keep that provenance explicit.

## Decision and next trigger

Decision remains **stop** for this implementation and **no profiling**. Preserve the pass/fail result and all frozen records. Reopen only through a new child after a concrete change to the hypothesis or protocol, unused seeds, verified controls and output path, and a forecast committed before comparisons. A later study may proceed to a separate performance forecast only if the new durability gate passes. No such study is authorized by this retrospective.

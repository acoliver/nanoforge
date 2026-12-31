# Fresh durability child with corrected ModuleDict lookup

This child branches from `head-tail-fresh`; it leaves that plan, outcome and evidence unchanged. The child uses new comparison labels 5111–5113. Labels 3111–3113 and 4111–4113 are excluded. Throwaway seed 990731 is only a harness pilot and earns no hit.

## Preflight pilot

Before the new plan and forecast were frozen, the corrected harness ran on the pinned CPU model with all pre-comparison controls and a complete throwaway-seed run. Fixture dimensions were d=64, 3 layers, 2 query heads, 1 KV head, sequence 16, batch 2, configured vocabulary 257; input and label tensors were `[2,16]` and complete logits were `[2,16,257]`. Dense repeat was exact, the class-129 omission gap was 0.0038957595825195312, tile-257 single-tile gap was 4.76837158203125e-7, the injected-gradient control moved its target by 0.34716010093688965, and the target optimizer group was the expected AdamW group located by object identity. The all-ignored row had a valid peer and the label fixture contained 0, 63, 64, 255, 256 and repeated labels.

The nonstudy comparison observed normalized ratio 0.2384185791015625 at tile 64/update 1, then a parameter gate miss at tile 64/update 4: `transformer.wte.weight`, difference 0.00023651123046875 against gate 0.0002, ratio 1.18255615234375. It stopped at that first miss; no second tile or later seed ran. This is evidence that the real-model harness executes its gates and stop path, not prospective evidence about seeds 5111–5113 and not a prediction hit. `pilot.json` preserves the fixture and measurements.

The initial successful pilot preceded the explicit shape assertion. The first assertion incorrectly expected 320 logits and stopped in a control because the pinned model's output was 257-wide. The expected shape was corrected to use the configured vocabulary and the final pilot passed. That was a harness assertion correction, not an observed model gate miss. The final pilot also reported no checked failure before the update-4 miss.

## Empirical prior and scope

The prior was committed before the child forecast. It records the earlier reused-seed screen's first valid miss only: seed 3111, tile 64, update 4, parameter difference 0.0003102421760559082 / 0.0002 = 1.551210880279541. Later observations after that screen's stop condition are excluded from the prior. The forecast is 1.25 above the ratio-1 threshold.

The Lean source `studies/optimizer-sensitivity/OptimizerSensitivity.lean#zero_to_small_gradient_witness` proves a scalar first-step witness under its mathematical assumptions. The witness demonstrates a possible epsilon-sensitive change in normalized direction for the specified values. It does not establish this model's gradients, transfer to pinned finite-precision optimizer behavior, fresh-seed frequency or sign, a multi-update bound, or speed or quality effects. The empirical forecast is grounded in the prior, not attributed to Lean.

The experiment's comparison protocol runs only after the prior, forecast and harness are committed. The harness stops globally on the first valid tolerance miss, failed control or nonfinite value. The actual result and every checkpoint reached will be recorded separately from this pilot.

## Frozen comparison result

The actual committed harness ran controls successfully on new seed 5111 and tile width 64. At checkpoint update 1, first miss was the parameter gate: `lm_head.weight` maximum difference 0.002288034651428461 versus 0.0002, ratio 11.440173257142305. Second-input logits differed by 0.004798084497451782 versus 0.002, also over its gate; CE difference was 4.76837158203125e-7, gradient difference 2.9802322387695312e-8, and optimizer-state tensor difference 3.3527612686157227e-8. All checked values were finite and optimizer clocks matched. The harness stopped immediately at this first checkpoint miss. No tile-257 arm and no later seed ran. This is a valid durability miss, not a broken control.

The frozen harness wrote its compact JSON to a directory named `studies/head-tail-module-map/`, omitting `fresh-` from the child slug. The exact generated file was moved without editing its contents to this child directory as `cpu.json`; the process output is `runs/head-tail-fresh-module-map-cpu.log`. No comparison was rerun. The output also emitted a nonfatal PyTorch scalar-conversion warning from the existing max-difference collection.

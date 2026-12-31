# Model: ordered full-support tiled cross-entropy

## Claim and definition

For logits `x : Vec R n`, target `y : Fin n`, and tiles whose flattened sequence is exactly `List.finRange n`, `NanoForge.tiledCE` equals the dense CE value under the same `Ops R` operations:

```text
z = foldr (j, z) => add (exp (x[j])) z  0
CE(x, y) = log(z) - x[y]
```

The tiled fold preserves class order and includes the entire support, including the tail tile. The exact Lean statements are [`tiledCE`](../NanoForge/Vocabulary.lean#L6), [`tiledCE_spec`](../NanoForge/Vocabulary.lean#L13), and [`tiled_training`](../NanoForge/Vocabulary.lean#L35). `tiled_training` lifts the identity through the modeled trainer when both sides use the same abstract operations and state transition.

## Assumptions and boundary

This identity assumes a correct full ordered partition and identical `Ops` semantics. It is not a theorem about PyTorch's particular reduction order, floating-point rounding, checkpointing, peak memory, runtime, or quality. The model's theorem is algebraic in the supplied operations; empirical implementations can differ numerically. The nonstudy bridge checks one deterministic fixture, not every shape or device. See the [full model map](../docs/model.md).

## Evidence chain and current result

- [One-step head comparison plan](../plans/head-parity.json), [outcome](../outcomes/head-parity.json), and the [head-tail numerical study](../studies/head-tail/cpu.json).
- [Fresh durability plan](../plans/head-tail-fresh-module-map.json), [frozen forecast](../predictions/head-tail-fresh-module-map/forecast.json), [compact evidence](../studies/head-tail-fresh-module-map/cpu.json), and [report](../reports/head-tail-fresh-module-map.md).
- [Retrospective](../retrospectives/head-tail-predictiveness.md) covers the valid fresh miss and why its scale was not predicted.

The fresh comparison stopped at update 1 on seed 5111: parameter difference 0.002288034651428461 against 0.0002, ratio 11.440173257142305. That is an implementation durability result for the tested fixture, not evidence against the Lean identity under its premises and not proof of a particular numerical cause. No speed or quality result was measured.

## What would change the decision

A new durability claim requires a new study ID, unused labels, controls and output path verified in preflight, and a forecast committed before measurements. Do not reuse the stopped plan. A performance claim is separate and needs an end-to-end comparison against dense and a position-chunked alternative, with memory and full-step cost measured.

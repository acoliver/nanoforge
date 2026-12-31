# Mathematical models

This directory holds reusable mathematical statements and their scope. It does not replace the Lean source or the study register. Keep formal definitions and proofs in `NanoForge/` or a study-specific Lean file, then link to them here. Keep measured constants and historical inequalities in the study that produced them.

## Current map

- [Model map and proof obligations](../docs/model.md) describes the modeled nanochat computation, its contracts, and the boundary between theorem and implementation.
- [Full-support tiled-loss model](full-support-tiled-loss.md) gives the equation, assumptions, Lean proof chain, evidence, and current boundary; source declarations are [`tiledCE_spec`](../NanoForge/Vocabulary.lean#L13) and [`tiled_training`](../NanoForge/Vocabulary.lean#L35).
- [Head-tail sensitivity witness](../studies/optimizer-sensitivity/OptimizerSensitivity.lean#zero_to_small_gradient_witness) is a scalar example of epsilon-sensitive normalized updates. It does not predict the observed model's gradient, drift, or cause of failure. See the [measured comparison](../reports/optimizer-sensitivity.md).
- [Normalized prefix-count training target](count-teacher-training-screen.md) links the `Counts.lean` scoring/training counterexample to the first frozen d4 screen and its formal outcome.
- [Count-teacher mass dilution](count-teacher-mass-dilution.md) records the conditional dilution result, failed log-score gate and scope limits.
- [Independent prefix-count replication](count-teacher-prefix-counts.md) records the three-seed BPB contrasts, Lean lookup boundary, timing and incomplete control gates.
- [AdamW lazy row replay](adamw-lazy-row-replay.md) proves ordered replay equality and the finite m-step clock law, with a pinned CPU screen and the cost of final flushes.
- [Past-only count-teacher child](count-teacher-past-only-child.md) links the frozen online-count forecast to its token-byte preflight failure and unmeasured boundary.
- [Online count-teacher fresh-shard child](count-teacher-online-shard1-child.md) records the new split, forecast hit, three-seed BPB contrasts and scope limits.
- [Count-unigram objective](count-unigram-objective.md) records the online unigram target, matched four-arm BPB results, cost and bounded inference limits.
- [Uniform count-teacher control](count-teacher-uniform-control.md) compares the uniform smoothing arm with conditional counts, separates the observed contrast from its arithmetic prior, and records its boundaries.
- [Actual batch row trace series](actual-batch-row-trace-series.md) defines logical row-step accounting over 64 local batches, links the conditional Lean replay theorem, and records the unscored trace boundary.
- [Head-tail study boundary](../studies/head-tail/HeadTail.lean) records its Lean boundary. The fresh module-map miss is reported in [the study report](../reports/head-tail-fresh-module-map.md) and [retrospective](../retrospectives/head-tail-predictiveness.md).
- [Synthetic centered-spectrum reconstruction](stride-four-centered-spectrum.md) states the stipulated spectrum arithmetic, Lean scope, unscored raw output, and boundary against real checkpoint claims.
- [Conditional AdamW margin bound](adamw-margin-bound.md) records the first-step scalar derivation, concrete Lean ratio check and failed numerical applicability pilot.

## Model record convention

For each proposed model, state: object and units; assumptions and quantifiers; equation or Lean declaration; what is derived versus conjectured; a boundary case or counterexample; observable prediction; and links to proof, frozen forecast, evidence, outcome, and retrospective. Identify exactly where abstract arithmetic, finite precision, optimizer state, data, and wall-clock behavior enter. Never present a theorem as an empirical cause unless the experiment identifies that link.

Use this short skeleton when a new model needs a landing page:

```markdown
# Model: <name>

**Claim and regime:** <one sentence>
**Definition:** <equation, units, quantifiers>
**Assumptions:** <list>
**Formal source:** <path#declaration>
**Prediction:** <observable and direction/magnitude>
**Boundary or counterexample:** <case>
**Evidence chain:** <plan> · <forecast> · <raw evidence> · <outcome>
**Scope:** <what this does not establish>
```

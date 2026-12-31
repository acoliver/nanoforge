# Gradient interference probe

**Claim and frozen forecast:** [Plan](../plans/gradient-interference-probe.json) and [forecast](../predictions/gradient-interference-probe/forecast.json) predicted a positive count-step minus ordinary-step probe loss change, +0.00827 nats/token, after one output-head SGD update at frozen nanochat states. The frozen threshold was zero.

**Regime and controls:** One Forge-bounded MPS launch used pinned nanochat d4 width 256, seeds 713060-713062, train row-groups 24-26 and probe row-group 54. Each seed compared ordinary CE, past-only online counts and uniform smoothing from the same initialization and training batch. The synthetic pilot passed a known-sign case, a no-op, a deliberately reversed predictor and the actual Forge parser. Raw input and text identity digests are in the [preflight record](../studies/gradient-interference-probe/preflight.json).

**Result:** Mean count-minus-ordinary probe CE was +0.0000034968058268229165 nats/token. The side was a numerical hit; each seed was positive. First-order predictions also had positive signs, but none exceeded its precommitted curvature bound, so none was sign-certified. The point forecast was about 2,365 times the observed mean. [Per-seed evidence](../studies/gradient-interference-probe/evidence.json) records predictions, probe differences, Taylor remainders, bounds, gradient norms and fingerprints.

**Decision:** Stop this line at the random-initialization one-step screen. A threshold-side hit does not validate the transported scale or establish that gradient gating helps. No adaptive intervention was tested.

**Limits:** Three seeds, one batch per seed, 16 probe documents, one output-layer SGD step, frozen hidden states and no trained checkpoint. Count and uniform differences were nearly identical. The result does not establish AdamW behavior, cross-step persistence, downstream quality or training speed.

**Formal scope:** [Lean theorem](../studies/gradient-interference-probe/GradientInterference.lean#positiveMarginPredictsHarm) proves the sign implication if a symmetric remainder bound is smaller than the first-order margin. It does not prove the data, gradient, curvature or measured remainder assumptions. Published context: Bengio, Pineau and Precup, [“Interference and Generalization in Temporal Difference Learning”](https://arxiv.org/abs/2003.06350), define the gradient inner product as a first-order influence measure; Yu et al., [“Gradient Surgery for Multi-Task Learning”](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf), discuss why gradient conflict alone does not determine harm and identify curvature as a factor. Those papers motivate the local diagnostic, not this language-model result.

**Retrospective:** [Forecast review](../retrospectives/gradient-interference-probe.md).

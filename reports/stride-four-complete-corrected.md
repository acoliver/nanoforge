# Corrected complete-update stride-four child

**Claim and frozen forecast:** The child plan and forecast froze a 0% expected mean saving, a 5% technical threshold, and a separate 10% usefulness hurdle. The usefulness hurdle is an engineering screen, not a commercial ROI estimate. See [plan](../plans/stride-four-complete-corrected.json) and [forecast](../predictions/stride-four-complete-corrected/forecast.json).

**Regime and controls:** A disposable seed 76410 ran two full updates per arm. Bypass equality, 14 causal cuts, all 512 labels, finite/nonzero candidate gradients, and the exact Forge parser passed. The pilot is excluded. Before reserved seeds 76411-76413, preflight found load averages 16.19/23.90/35.91 on 16 CPUs and multiple unrelated processes above 80% CPU.

**Result:** Stopped before measurement. No fresh seed or reserved update ran; no time contrast, confidence interval, cost cap, or quality proxy is available. The [evidence](../studies/stride-four-complete-corrected/measurement.json) records the preflight. Failed-run and pilot timings receive no score.

**Decision:** Inconclusive, not a forecast miss. Both frozen thresholds remain untested. Forge's result record is [here](../predictions/stride-four-complete-corrected/result.json).

**Limits and next:** Three-seed uncertainty, runtime, memory, same-sequence loss and language quality are unobserved. The child is closed under its one-shot rule. A new attempt needs a new ID, unused seeds and a clear workload preflight.

**Formal scope:** [The five-percent cap theorem](../studies/stride-four-complete/StrideComplete.lean#five_percent_cap) bounds update count from measured costs; it predicts neither runtime nor quality.

**Retrospective:** [Review](../retrospectives/stride-four-complete-corrected.md).

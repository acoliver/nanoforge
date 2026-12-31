# AdamW margin test report

**Claim and frozen forecast:** [Plan](../plans/nf-adam-margin.json) predicted a 25x conditional scalar bound reduction from margin epsilon to 9 epsilon, with an 80% coverage gate for any real applicability screen.

**Regime and controls:** The Lean source compiled. One local Forge-bounded scalar pilot ran the Decimal boundary fixture before it could emit its required adapter.

**Result:** The pilot failed at `0/(abs(0)+0)`, raising `decimal.InvalidOperation: DivisionUndefined`. No scalar ratio, FP32 rounding comparison, model update, or coordinate coverage was measured. See [compact evidence](../studies/nf-adam-margin/evidence.json).

**Decision:** Inconclusive. Forge's numeric zero is an unavailable placeholder, not a measurement. The conditional fresh-seed screen was not run.

**Limits:** The Lean file proves the concrete 25x cross-product identity but not the general symbolic inequality. The frozen control incorrectly evaluated an undefined zero-gradient, zero-epsilon direction. The no-retry protocol prevents repairing this child.

**Next:** Close this child. Any continuation requires a new child with the symbolic proof and a corrected boundary fixture, frozen before measurement.

**Formal scope:** [Model record](../models/adamw-margin-bound.md).

**Retrospective:** [Review](../retrospectives/nf-adam-margin.md).

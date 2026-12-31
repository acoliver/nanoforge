# Positive-epsilon AdamW margin verification

The general first-step conditional bound now has a Lean Nat cross-multiplication proof. For fixed gradient difference, the squared-denominator bound at `9*eps` is 25 times smaller than at `eps`. The factor describes the bound only.

The scalar backend control failed its frozen FP32 rounding check because it subtracted near-unit parameters after small updates. No backend agreement or fresh-seed coverage was established. The pinned-model stage stopped before updates, as specified by the child stop rule. See the [plan](../plans/nf-adam-margin-epsilon.json), [forecast](../predictions/nf-adam-margin-epsilon/forecast.json), [proof](../studies/nf-adam-margin-epsilon/AdamMarginEpsilon.lean), [evidence](../studies/nf-adam-margin-epsilon/evidence.json), [outcome](../outcomes/nf-adam-margin-epsilon.json), and [retrospective](../retrospectives/nf-adam-margin-epsilon.md).

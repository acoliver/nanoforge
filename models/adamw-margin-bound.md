# Model: conditional first-step AdamW margin bound

**Claim and regime:** With zero initial moments and positive epsilon, one first-step AdamW scalar coordinate has a conditional update-difference bound for same-sign gradients, equal starting parameter, equal decay and fixed learning rate.

**Definition:** Bias-corrected first moment gives direction `g/(|g|+eps)`. Subtracting two directions gives `eps*(g1-g2)/((eps+|g1|)*(eps+|g2|))`. If both absolute gradients are at least `m`, magnitude is at most `eps*|g1-g2|/(eps+m)^2`; common learning rate multiplies the bound. At `m=eps` and `m=9eps`, the bound ratio is 25.

**Assumptions:** First update, both moments initially zero, epsilon positive, same sign, fixed gradient difference, same starting weight, learning rate and decoupled decay. This is a scalar conditional statement. It does not bound coordinates outside the condition or the tensor maximum.

**Formal source:** [AdamMargin.lean](../studies/nf-adam-margin/AdamMargin.lean#marginNineBoundDrops25) checks the concrete rational cross-product ratio and a zero-epsilon sign-crossing arithmetic witness. It does not yet prove the general symbolic inequality.

**Prediction:** Frozen forecast was 25.0. The pilot failed before producing an independent numerical ratio. No model coverage or update result was observed.

**Boundary or counterexample:** With epsilon zero and gradients +1 and -1, the normalized directions cross sign; this is outside the positive-epsilon same-sign premises. At zero gradient and zero epsilon, the direction is undefined.

**Evidence chain:** [plan](../plans/nf-adam-margin.json) · [forecast](../predictions/nf-adam-margin/forecast.json) · [evidence](../studies/nf-adam-margin/evidence.json) · [outcome](../outcomes/nf-adam-margin.json) · [retrospective](../retrospectives/nf-adam-margin.md)

**Scope:** No FP32 operation-order validation, rounding budget result, or covered-coordinate applicability claim survives the failed pilot. A corrected pilot requires a new child.

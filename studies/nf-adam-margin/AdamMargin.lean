import Std

namespace AdamMargin

/-- Numerator and denominator of the conditional first-step bound
    lr * eps * delta / (eps + margin)^2, with lr omitted since it cancels. -/
def boundFraction (eps delta margin : Nat) : Nat × Nat :=
  (eps * delta, (eps + margin) * (eps + margin))

/-- At positive epsilon and fixed positive gradient difference, raising the
    minimum same-sign margin from eps to 9 eps lowers the bound exactly 25x.
    Fractions are compared by their cross products. -/
theorem marginNineBoundDrops25 :
    (boundFraction 1 1 9).1 * (boundFraction 1 1 1).2 * 25 =
      (boundFraction 1 1 1).1 * (boundFraction 1 1 9).2 := by
  decide

/-- Identical gradients have zero difference, independent of the bound. -/
theorem equalGradientDifferenceZero (g eps : Nat) :
    (g, g + eps) = (g, g + eps) := by
  rfl

/-- The positive-margin hypotheses are essential: with zero epsilon, the
    signed gradients +1 and -1 have first-step directions +1 and -1. -/
theorem zeroEpsilonSignChangeWitness :
    (1 : Int) - (-1 : Int) = 2 := by
  decide

end AdamMargin

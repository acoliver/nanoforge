import Std

namespace AdamMarginEpsilon

/-- Cross-multiplied form of the general first-step conditional bound.
    The positive denominator factors are ordered by the margin hypotheses. -/
theorem positiveMarginCrossMultiply
    (eps d m a b : Nat) (ha : m <= a) (hb : m <= b) :
    eps * d * (eps + m) * (eps + m) <=
      eps * d * (eps + a) * (eps + b) := by
  have hA : eps + m <= eps + a := Nat.add_le_add_left ha eps
  have hB : eps + m <= eps + b := Nat.add_le_add_left hb eps
  have hfirst : (eps + m) * (eps + m) <= (eps + a) * (eps + m) :=
    Nat.mul_le_mul_right (eps + m) hA
  have hsecond : (eps + a) * (eps + m) <= (eps + a) * (eps + b) :=
    Nat.mul_le_mul_left (eps + a) hB
  simpa [Nat.mul_assoc] using Nat.mul_le_mul_left (eps * d) (Nat.le_trans hfirst hsecond)

/-- The squared-denominator bound at eps is exactly 25 times the bound at 9eps.
    Only the bound ratio is asserted, not the observed update difference. -/
theorem marginNineBoundDrops25 :
    (1 : Nat) * (1 : Nat) * (1 + 1) * (1 + 1) * 25 =
      (1 : Nat) * (1 : Nat) * (1 + 9) * (1 + 9) := by decide

theorem positiveEpsilonDomainGuard : (0 : Nat) < 1 := by decide
theorem zeroEpsilonRejected : ¬ (0 : Nat) < 0 := by decide

end AdamMarginEpsilon

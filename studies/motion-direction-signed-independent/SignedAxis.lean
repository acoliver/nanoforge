import Std

/-!
A signed scalar is not determined by magnitude-only summaries. This proves an
identifiability distinction, not that the signed feature predicts any measured
future change. The empirical test must still fit its axis only on fit documents.
-/
namespace SignedAxis

set_option autoImplicit false

def squared (x : Int) : Int := x * x

def projection (displacement axis : Int) : Int := displacement * axis

theorem magnitude_unchanged_by_reflection (x : Int) :
    squared x = squared (-x) := by
  simp [squared, Int.neg_mul_neg]

theorem fixed_axis_projection_changes_sign (x axis : Int) :
    projection (-x) axis = -projection x axis := by
  simp [projection, Int.neg_mul]

theorem magnitude_cannot_recover_signed_value (f : Int → Int) :
    ¬ (∀ x, f (squared x) = x) := by
  intro h
  have positive := h 1
  have negative := h (-1)
  simp [squared] at positive negative
  omega

end SignedAxis

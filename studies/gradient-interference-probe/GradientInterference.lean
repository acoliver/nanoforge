import Std

namespace GradientInterference
set_option autoImplicit false

def observedUnits (prediction remainder : Int) : Int := prediction + remainder

/-- A first-order sign is valid when the measured integer remainder is bounded
by less than the predicted margin. The error bound is an empirical premise. -/
theorem positiveMarginPredictsHarm
    (prediction remainder bound : Int)
    (lower : -bound ≤ remainder)
    (margin : bound < prediction) :
    0 < observedUnits prediction remainder := by
  unfold observedUnits
  omega

theorem negativeMarginPredictsHelp
    (prediction remainder bound : Int)
    (upper : remainder ≤ bound)
    (margin : prediction < -bound) :
    observedUnits prediction remainder < 0 := by
  unfold observedUnits
  omega

theorem identicalUpdateNoop (change : Int) (sameUpdate : change = 0) :
    change = 0 := sameUpdate

end GradientInterference

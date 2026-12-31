import Std

/-!
# Arithmetic check for the uniform-control prior

The endpoints are assumed engineering inputs: a zero contrast and a prior
permutation-minus-count contrast of 0.00032834244 BPB. In units of 10⁻¹¹ BPB,
the midpoint is an exact integer calculation. This checks only the arithmetic
and positive sign, not training or any observed uniform result.
-/
namespace UniformPrior
set_option autoImplicit false

def nullUnits : Nat := 0
def permutationUnits : Nat := 32834244
def forecastUnits : Nat := 16417122

theorem midpoint : forecastUnits * 2 = permutationUnits := by decide

theorem aboveNull : nullUnits < forecastUnits := by decide

end UniformPrior

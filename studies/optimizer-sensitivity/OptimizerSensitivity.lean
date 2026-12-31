import Std

namespace OptimizerSensitivity

/-- The nonnegative first-step Adam direction g/(g+eps), stored as a fraction. -/
def firstAdamCoordinate (gradient epsilon : Nat) :=
  (gradient, gradient + epsilon)

theorem zero_to_small_gradient_witness :
    firstAdamCoordinate 0 1 = (0, 1) ∧
    firstAdamCoordinate 1 1 = (1, 2) := by
  decide

end OptimizerSensitivity

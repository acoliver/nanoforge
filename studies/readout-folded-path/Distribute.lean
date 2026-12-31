import Std

theorem distribute_remote_over_local (r c d : Nat) :
    r * c + r * d = r * (c + d) := by
  rw [Nat.mul_add]

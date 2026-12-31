import Std

/-!
A finite scaled spectrum for one synthetic centered-target example. Energy is
scaled by four: 256 singular values of 1 contribute 4 each, and 128 singular
values of 1/2 contribute 1 each. The statement is conditional on that declared
spectrum; it does not prove a decoder rank theorem or say a real checkpoint has
these singular values.
-/
namespace StrideSpectrum

def totalEnergy : Nat := 256 * 4 + 128

def tailEnergy (kept : Nat) : Nat :=
  if kept ≤ 256 then (256 - kept) * 4 + 128 else 384 - kept

theorem total_energy : totalEnergy = 1152 := by decide

theorem rank32_tail_energy : tailEnergy 256 = 128 := by decide

theorem rank48_tail_energy : tailEnergy 384 = 0 := by decide

theorem rank32_fraction_is_one_ninth : 9 * tailEnergy 256 = totalEnergy := by decide

end StrideSpectrum

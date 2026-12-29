import SparseNanochat
namespace D22
open SparseNanochat
/-- Full-window d22. Slots are allocated capacity, not a count of active IDs.
Dense control uses the same vocabulary, not a different tokenizer. -/
def D := products 22 1408 2048 65536
def S := products 22 1408 2048 27776
theorem dimensions :
    6*2048*26 = 319488 ∧ 319488*17000 = 5431296000 ∧
    27756 ≤ 27776 ∧ 27776 < 27756+32 ∧ 27776 % 32 = 0 ∧
    D = 679115008 ∧ S = 625948928 ∧
    7828*D < (D-S)*100000 ∧ (D-S)*100000 < 7829*D := by decide +kernel
theorem idealBudget (k : Nat) :
    (10*(k*S) ≤ 9*(17000*D) ↔ k ≤ 16599) ∧
    (2*(k*S) ≤ 17000*D ↔ k ≤ 9221) := by
  unfold S D products
  omega
theorem idealHeadOnly (u : Nat) :
    2*products 22 1408 2048 u > D := by
  unfold D products
  omega
/-- Input embedding plus 11 value tables and one output head.
The fixed input capacity is max(fixed_u_max, grad_accum_u_max). -/
theorem resident :
    slots 1408 12 65536 65536 = 1199570944 ∧
    slots 1408 12 27776 27776 = 508411904 ∧
    27776 * 512 = 217 * 65536 := by decide +kernel
/-- Given identical CLI rates, no extra ramp and nonzero common factors,
the squared ratio of sparse to dense vocabulary rates is width / 768. -/
theorem widthFactor :
    (1354:Nat)^2 * 768 < 1408*1000^2 ∧ 1408*1000^2 < 1355^2*768 := by decide +kernel
#print axioms dimensions
#print axioms idealBudget
#print axioms idealHeadOnly
#print axioms resident
#print axioms widthFactor
end D22

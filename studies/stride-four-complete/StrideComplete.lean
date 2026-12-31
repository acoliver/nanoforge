import Std

namespace StrideComplete

/-- For a baseline budget of n dense updates, a candidate update costing
c units can use at most the integer quotient below while retaining a target
fractional saving. This is a cost bound only: it says nothing about how many
updates either optimizer needs to reach a specified quality. -/
def withinBudget (q n cBase cCandidate updates : Nat) : Prop :=
  q * (updates * cCandidate) ≤ (q - 1) * (n * cBase)

theorem candidate_update_cap (q n cBase cCandidate updates : Nat)
    (hq : 0 < q) (hc : 0 < cCandidate) :
    withinBudget q n cBase cCandidate updates ↔
      updates ≤ ((q - 1) * (n * cBase)) / (q * cCandidate) := by
  unfold withinBudget
  have hmul : q * (updates * cCandidate) = updates * (q * cCandidate) := by
    calc
      q * (updates * cCandidate) = (q * updates) * cCandidate := by rw [Nat.mul_assoc]
      _ = (updates * q) * cCandidate := by rw [Nat.mul_comm q updates]
      _ = updates * (q * cCandidate) := by rw [Nat.mul_assoc]
  rw [hmul, Nat.le_div_iff_mul_le (Nat.mul_pos hq hc)]

/-- The 5% threshold, with measured mean complete-update costs in common
units. The candidate cap is measured from update costs, not forward FLOPs. -/
theorem five_percent_cap (n baseStep candidateStep updates : Nat)
    (hc : 0 < candidateStep) :
    withinBudget 20 n baseStep candidateStep updates ↔
      updates ≤ (19 * (n * baseStep)) / (20 * candidateStep) := by
  exact candidate_update_cap 20 n baseStep candidateStep updates (by decide) hc

/-- In particular, a cap above n is the maximum tolerable number of extra
candidate updates under the time target. Quality equivalence remains an
independent empirical premise. -/
theorem extra_updates_cap (n baseStep candidateStep updates : Nat)
    (hc : 0 < candidateStep) (hn : n ≤ updates) :
    withinBudget 20 n baseStep candidateStep updates ↔
      n ≤ (19 * (n * baseStep)) / (20 * candidateStep) ∧
      updates - n ≤ (19 * (n * baseStep)) / (20 * candidateStep) - n := by
  rw [five_percent_cap n baseStep candidateStep updates hc]
  omega

end StrideComplete

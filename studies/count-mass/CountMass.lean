import Std

/-!
# Count-teacher pseudocount mass bounds

This study-specific arithmetic treats one observed pair as one empirical mass
unit. The old rule contributes 0.5 per vocabulary ID, hence 16,384 prior
units for V = 32,768. The 64-update, batch-2, sequence-64 screen has at most
8,192 counted pairs. This says nothing about the distribution of those pairs
across prefixes or model learning.
-/
namespace CountMass

 def vocabulary : Nat := 32768
 def oldPriorMass : Nat := vocabulary / 2
 def maxObservations : Nat := 64 * 2 * 64

theorem old_empirical_share_at_most_one_third (n : Nat) (h : n ≤ maxObservations) :
    3 * n ≤ oldPriorMass + n := by
  dsimp [maxObservations, oldPriorMass, vocabulary] at *
  omega

theorem old_prior_exceeds_observation_budget :
    maxObservations < oldPriorMass := by
  decide

theorem single_total_prior_is_smaller : 1 < oldPriorMass := by
  decide

end CountMass

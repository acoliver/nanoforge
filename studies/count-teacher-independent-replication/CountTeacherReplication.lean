import Std

namespace CountTeacherReplication

def rawMass (row : List Int) : Int := row.foldr (· + ·) 0

def smoothedMass (alpha : Int) (row : List Int) : Int :=
  rawMass row + (Int.ofNat row.length) * alpha

theorem smoothing_mass (alpha : Int) (row : List Int) :
    smoothedMass alpha row = rawMass row + (Int.ofNat row.length) * alpha := rfl

/-- A prefix-only lookup cannot depend on later tokens: the key at t is t-1. -/
def prefixKey (tokens : Nat → Nat) (t : Nat) : Option Nat :=
  if t = 0 then none else some (tokens (t - 1))

theorem prefixKey_causal (x y : Nat → Nat) (t : Nat)
    (samePast : ∀ j, j < t → x j = y j) :
    prefixKey x t = prefixKey y t := by
  unfold prefixKey
  split
  · rfl
  · congr 1
    exact samePast (t - 1) (by omega)

/-- Relabeling a prefix key selects a stored row without changing its contents. -/
def shuffledLookup (perm : Nat → Nat) (rows : Nat → List Int) (p : Nat) := rows (perm p)

theorem shuffled_row_is_stored_row (perm : Nat → Nat) (rows : Nat → List Int) (p : Nat) :
    shuffledLookup perm rows p = rows (perm p) := rfl

#print axioms smoothing_mass
#print axioms prefixKey_causal
end CountTeacherReplication

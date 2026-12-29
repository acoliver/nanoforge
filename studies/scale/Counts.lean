import Std

/-!
# A normalized count mixture can help scoring without changing training

This is a binary continuation model for one repeated context. The probability of
a symbol is its integer mass divided by the row sum. Both compared rows have
sum 6, so likelihood comparisons cancel the same denominator. Since negative
logarithm is decreasing, larger likelihood means lower total log loss. Lean
checks the exact product comparisons, including the exponentiated 0.005 BPB
criterion. No real logarithm or floating-point operation is evaluated here.

This is an existence and impossibility example, not a fitted nanochat model.
-/
namespace Counts
set_option autoImplicit false

structure Row where
  a : Nat
  b : Nat
  deriving DecidableEq

def mass (x : Row) := x.a + x.b
def add (x y : Row) : Row := ⟨x.a + y.a, x.b + y.b⟩

/-- If input masses coincide and are positive, normalizing the sum is the
equal-weight mixture of the two distributions. -/
theorem normalized (x y : Row) (h : mass x = mass y) :
    mass (add x y) = 2 * mass x := by
  unfold mass at *
  simp only [add]
  omega

def base : Row := ⟨1, 2⟩
def observedA : Row := ⟨3, 0⟩

/-- A corpus of n positive observations, all A, yields the point mass on A.
Scaling the probability by three is exact for this particular corpus. -/
def corpus (n : Nat) : Row := ⟨(3*n)/n, 0/n⟩

theorem point_mass {n : Nat} (hn : 0 < n) : corpus n = observedA := by
  simp [corpus, observedA, Nat.mul_div_cancel _ hn]

def ordinary := add base base
def enriched := add base observedA

theorem rows : mass ordinary = 6 ∧ mass enriched = 6 ∧
    ordinary = ⟨2,4⟩ ∧ enriched = ⟨4,2⟩ := by decide

/-- Likelihood numerator for one particular held-out sequence containing h
occurrences of A (count hits) and m of B (count misses), in any order. -/
def likelihood (row : Row) (h m : Nat) := row.a ^ h * row.b ^ m

theorem powers (h m : Nat) :
    likelihood ordinary h m = 2 ^ (h + 2*m) ∧
    likelihood enriched h m = 2 ^ (2*h + m) := by
  change 2^h * 4^m = _ ∧ 4^h * 2^m = _
  rw [Nat.pow_add, Nat.pow_add 2 (2*h) m, Nat.pow_mul, Nat.pow_mul 2 2 h]
  exact ⟨rfl,rfl⟩

theorem improves_iff (h m : Nat) :
    likelihood ordinary h m < likelihood enriched h m ↔ m < h := by
  rw [(powers h m).1, (powers h m).2, Nat.pow_lt_pow_iff_right (by decide : 1 < 2)]
  omega

/-- The ratio of enriched to ordinary likelihood is exactly 2^h / 2^m. -/
theorem likelihood_ratio (h m : Nat) :
    likelihood enriched h m * 2^m = likelihood ordinary h m * 2^h := by
  rw [(powers h m).1, (powers h m).2, ← Nat.pow_add, ← Nat.pow_add]
  congr 1
  omega

/-- For positive byte count B, a gain of at least 1/200 bits per byte means
(L_enriched / L_ordinary)^200 >= 2^B. Unchanged positions cancel in the
likelihood ratio but still count towards B. -/
def clears (h m bytes : Nat) : Prop :=
  2^bytes * (likelihood ordinary h m)^200 ≤ (likelihood enriched h m)^200

theorem threshold (h m bytes : Nat) :
    clears h m bytes ↔ (200*(h+m) + bytes + 399)/400 ≤ h := by
  unfold clears
  rw [(powers h m).1, (powers h m).2, ← Nat.pow_mul, ← Nat.pow_mul,
      ← Nat.pow_add, Nat.pow_le_pow_iff_right (by decide : 1 < 2)]
  omega

/-- Across 20,000 one-byte predictions, the precise boundary is 10,050 hits. -/
theorem coverage_example :
    clears 10050 9950 20000 ∧ ¬ clears 10049 9951 20000 := by
  rw [threshold, threshold]
  decide

/-- For any positive training size and any positive evaluation size, the same
count model can win or lose. The unseen B cases have positive mixture mass. -/
theorem same_sizes {train n : Nat} (ht : 0 < train) (hn : 0 < n) :
    let model := add base (corpus train)
    likelihood ordinary n 0 < likelihood model n 0 ∧
    likelihood model 0 n < likelihood ordinary 0 n := by
  rw [point_mass ht]
  change likelihood ordinary n 0 < likelihood enriched n 0 ∧
    likelihood enriched 0 n < likelihood ordinary 0 n
  rw [improves_iff, (powers 0 n).2, (powers 0 n).1,
    Nat.pow_lt_pow_iff_right (by decide : 1 < 2)]
  omega

/-- Arbitrary deterministic optimizer, including any state needed for its
learning-rate schedule. The training stream is the same repeated context/A. -/
def run {S : Type} (update : S → Row → S) (target : Row) (s : S) : Nat → S
  | 0 => s
  | k + 1 => update (run update target s k) target

/-- The mixed scorer strictly wins on all-A evaluation. Yet replacing one-hot
targets by a half one-hot, half count mixture produces the identical training
trajectory. Both training inputs use integer rows of mass six. This refutes
the implication from a scoring win to a saving in optimizer steps. -/
theorem no_training_implication {S : Type} (update : S → Row → S) (s : S)
    {n : Nat} (hn : 0 < n) :
    likelihood ordinary n 0 < likelihood (add base (corpus n)) n 0 ∧
    ∀ k, run update (add observedA (corpus n)) s k =
         run update (add observedA observedA) s k := by
  exact ⟨(same_sizes hn hn).1, by rw [point_mass hn]; exact fun _ => rfl⟩

end Counts

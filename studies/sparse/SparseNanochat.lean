import Std

/-!
Two paths of a causal LM at the same weights. No run logs, dimensions,
benchmark scores, fitted coefficients or benchmark thresholds are imported.
Masses are nonnegative integers in common units. A positive target and
denominators are required when reading cross-products as probabilities.
The real-softmax calculus bridge is given separately in README.md.
-/
namespace SparseNanochat
set_option autoImplicit false

section Storage
variable {Id Slot Row : Type}

/-- A correct inverse on referenced IDs suffices, even for a changing slot layout. -/
theorem gatheredInputs (table : Id → Row) (decode : Slot → Id) (encode : Id → Slot)
    (ids : List Id) (ok : ∀ i ∈ ids, decode (encode i) = i) :
    (ids.map encode).map (fun s => table (decode s)) = ids.map table := by
  rw [List.map_map]
  apply List.map_congr_left
  intro x hx
  exact congrArg table (ok x hx)

/-- Same deterministic trunk on identical gathered embeddings gives identical
features. Include all side inputs (value lookups, positions, etc.) in the rows. -/
theorem trunk {H : Type} (table : Id → Row) (decode : Slot → Id) (encode : Id → Slot)
    (ids : List Id) (ok : ∀ i ∈ ids, decode (encode i) = i) (f : List Row → H) :
    f ((ids.map encode).map (fun s => table (decode s))) = f (ids.map table) :=
  congrArg f (gatheredInputs table decode encode ids ok)

/-- Row state includes parameter, moments and clock. The sparse write
agrees with a dense transition iff all skipped rows would be unchanged. -/
theorem exactWrite (old dense : Id → Row) (active : Id → Bool) :
    (fun i => if active i then dense i else old i) = dense ↔
    ∀ i, active i = false → old i = dense i := by
  constructor
  · intro h i e
    simpa [e] using congrFun h i
  · intro h
    funext i
    cases e : active i with
    | true => simp
    | false => simpa using h i e

/-- An inactive row that has accumulated positive first moment changes even
with a zero current gradient if a dense optimizer decays the moment. -/
theorem skippedMomentum (old num den : Nat) (p : 0 < old) (h : num < den) :
    num * old < den * old := Nat.mul_lt_mul_of_pos_right h p
end Storage

section Objective
/-- y/A is the conditional target probability and y/(A+O) the full one. -/
theorem targetInflation (y A O : Nat) (hy : 0 < y) :
    y*A < y*(A+O) ↔ 0 < O := by
  rw [Nat.mul_add]
  constructor
  · intro h
    cases O with
    | zero => simp at h
    | succ _ => omega
  · intro h
    exact Nat.lt_add_of_pos_right (Nat.mul_pos hy h)

/-- At any likelihood threshold p/q the dense test is exactly the sparse
test with a required extra margin p*O. -/
theorem neededMargin (y A O p q : Nat) :
    p*(A+O) ≤ q*y ↔ p*A+p*O ≤ q*y := by rw [Nat.mul_add]

/-- Per-coordinate differences on a common denominator A*(A+O).
On retained classes the one-hot label cancels. On excluded classes
the target is absent and each dense probability is lost. -/
def keptDiff (a A O : Nat) := a*(A+O) - a*A
def lostDiff (o A : Nat) := o*A
theorem retained (a A O : Nat) : keptDiff a A O = a*O := by
  unfold keptDiff
  rw [Nat.mul_add, Nat.add_sub_cancel_left]

private theorem sumTimes (l : List Nat) (v : Nat) :
    (l.map (fun x => x*v)).sum = l.sum*v := by
  induction l with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_mul]

/-- For any finite partition the L1 gap is twice omitted probability.
Divide by A*(A+O) for A>0. This is also the L1 gap of p-oneHot
vectors, i.e. CE logit derivatives under the analytic interpretation. -/
theorem l1 (inside outside : List Nat) :
    (inside.map (fun a => keptDiff a inside.sum outside.sum)).sum +
    (outside.map (fun o => lostDiff o inside.sum)).sum =
    2 * (inside.sum * outside.sum) := by
  simp only [retained, lostDiff, sumTimes]
  rw [Nat.mul_comm outside.sum inside.sum, Nat.two_mul]

/-- Two completions with identical active weights can give opposite full
top-1 decisions. Each may have arbitrarily many equal masked evaluations. -/
theorem hiddenCompetitor (y rival : Nat) (h : rival < y) :
    rival < y ∧ y < y+1 ∧ y*(y+rival+1) < y*(y+rival+(y+1)) := by
  have hy : 0 < y := by omega
  exact ⟨h, by omega, Nat.mul_lt_mul_of_pos_left (by omega) hy⟩

/-- The aggregate derivative for a shared class logit has the sign of
n*a - k*Z, with k labels of that class and common probabilities. -/
theorem directionFlip (n a k A O : Nat) :
    (k*A < n*a ∧ n*a < k*(A+O)) ↔
    (k*A < n*a ∧ n*a-k*A < k*O) := by
  rw [Nat.mul_add]
  omega

/-- Three labels A,B,B. Weight of A is 2, B is 2, omitted C is 3.
Dense derivative on A is negative and conditional derivative positive. -/
theorem oppositeGradient :
    1*(2+2) < 3*2 ∧ 3*2 < 1*(2+2+3) := by decide

/-- Compare A,B,B likelihoods for weights (2,2,2) versus (1,2,2).
Model 2 improves masked likelihood and worsens full likelihood. -/
def prefersSecond (a b c d e f : Nat) : Prop :=
    (a*b*b)*(d+e+f)^3 < (d*e*e)*(a+b+c)^3
theorem reversedRanking :
    prefersSecond 2 2 0 1 2 0 ∧ prefersSecond 1 2 2 2 2 2 := by
  unfold prefersSecond
  decide

/-- Comparing (1,1,2) with (1,2,2) on the same labels improves both.
A sparse improvement alone gives neither sign. -/
theorem alignedRanking :
    prefersSecond 1 1 0 1 2 0 ∧ prefersSecond 1 1 2 1 2 2 := by
  unfold prefersSecond
  decide
end Objective

section Cost
/-- Selected useful forward products per position: four attention projections,
two MLP projections with 4x expansion, lower triangle QK and probability*V,
and a padded head. Full causal window and equal Q/K/V widths. -/
def products (d w n slots : Nat) := w * (d*(12*w + (n+1)) + slots)
theorem headDelta (d w n u v : Nat) (h : u ≤ v) :
    products d w n v = products d w n u + w*(v-u) := by
  unfold products
  rw [← Nat.mul_add, Nat.add_assoc, Nat.add_sub_of_le h]

/-- Number of vocabulary entries in scalar units for allocated tables.
The effective input capacity in this implementation covers the union too. -/
def slots (width tables inputCap outputCap : Nat) :=
    width * (tables*inputCap + outputCap)
theorem tableDelta (w k v u : Nat) (h : u ≤ v) :
    slots w k v v = slots w k u u + w*((k+1)*(v-u)) := by
  unfold slots
  rw [← Nat.mul_add, Nat.add_mul, Nat.one_mul, Nat.mul_sub_left_distrib]
  have := Nat.mul_le_mul_left k h
  apply congrArg (fun t : Nat => w*t)
  omega

/-- Exact boundary for a required time ratio p/q. Costs measured in one
common unit. H includes candidate-only setup and recovery. -/
theorem deadline (B c H p q k : Nat) (hc : 0 < c) (hq : 0 < q) :
    q*(H+c*k) ≤ p*B ↔ q*H ≤ p*B ∧ k ≤ (p*B-q*H)/(q*c) := by
  rw [Nat.mul_add, ← Nat.mul_assoc, Nat.le_div_iff_mul_le (Nat.mul_pos hq hc),
      Nat.mul_comm k (q*c)]
  omega

/-- Full-graph cost includes everything outside the vocabulary operation.
A faster head is insufficient when added work exceeds what it saves. -/
theorem stepBreakEven (shared denseHead sparseHead extra : Nat) :
    shared+sparseHead+extra < shared+denseHead ↔ sparseHead+extra < denseHead := by omega
end Cost
end SparseNanochat

namespace SparseNanochat
/-- Two observed labels, one shared predicted distribution, support restricted
to those labels. If they differ, joint likelihood is a*b/(a+b)^2. Uniform
odds give 1/4. This checks strict optimality whenever a ≠ b via the square gap.
For identical labels the restricted set is a singleton, so both probabilities
are 1 for every positive mass. No sampling distribution is assumed. -/
private theorem square_gap (a h : Nat) :
    (a+(a+h))^2 = 4*(a*(a+h)) + h*h := by
  simp only [Nat.pow_two, Nat.mul_add, Nat.add_mul, Nat.mul_comm h a]
  omega

theorem pairUniform (a b : Nat) (hne : a ≠ b) :
    4*(a*b) < (a+b)^2 := by
  rcases Nat.lt_or_gt_of_ne hne with h|h
  · have pos := Nat.mul_pos (show 0 < b-a by omega) (show 0 < b-a by omega)
    have eq := square_gap a (b-a)
    rw [Nat.add_sub_of_le (Nat.le_of_lt h)] at eq
    omega
  · have pos := Nat.mul_pos (show 0 < a-b by omega) (show 0 < a-b by omega)
    have eq := square_gap b (a-b)
    rw [Nat.add_sub_of_le (Nat.le_of_lt h)] at eq
    rw [Nat.mul_comm a b, Nat.add_comm a b]
    omega

/-- For a fixed predictor, if the full target wins, dropping rivals cannot
make it lose. Conversely an omitted rival may change the decision. -/
theorem preserveWinner (target : Nat) (inside outside : List Nat)
    (h : ∀ x ∈ inside ++ outside, x < target) :
    ∀ x ∈ inside, x < target := by
  intro x hx
  exact h x (List.mem_append_left _ hx)

/-- When the retained winner exceeds total omitted mass it wins globally.
This is sufficient, not necessary. -/
theorem certifyWinner (target : Nat) (inside outside : List Nat)
    (h : ∀ x ∈ inside, x < target) (budget : outside.sum < target) :
    ∀ x ∈ inside ++ outside, x < target := by
  intro x hx
  cases List.mem_append.mp hx with
  | inl hi => exact h x hi
  | inr ho =>
    have le : x ≤ outside.sum := by
      clear budget hx
      induction outside with
      | nil => simp at ho
      | cons y ys ih =>
        rw [List.sum_cons]
        cases List.mem_cons.mp ho with
        | inl e => omega
        | inr hm => have := ih hm; omega
    exact Nat.lt_of_le_of_lt le budget

/-- Union completeness across microbatches at the ID level. A runtime
implementation must still implement the specified mapping and mask. -/
theorem included {Id : Type} (window : List (List Id × List Id)) (x y : List Id)
    (batch : (x,y) ∈ window) (t : Id) (present : t ∈ x ∨ t ∈ y) :
    t ∈ window.flatMap (fun b => b.1 ++ b.2) := by
  exact List.mem_flatMap.mpr ⟨(x,y),batch,List.mem_append.mpr present⟩

/-- The mean CE gap of a block is controlled by the product of retained
fractions. Verify its equivalent likelihood factor without logarithms. -/
def prod (xs : List (Nat × Nat)) (f : Nat × Nat → Nat) := xs.foldr (fun x y => f x * y) 1
theorem blockRetention (p q : Nat) (xs : List (Nat × Nat))
    (each : ∀ x ∈ xs, p*(x.1+x.2) ≤ q*x.1) :
    p^xs.length * prod xs (fun x => x.1+x.2) ≤ q^xs.length * prod xs Prod.fst := by
  induction xs with
  | nil => simp [prod]
  | cons x xs ih =>
    have head := each x (by simp)
    have rest := ih (fun y hy => each y (List.mem_cons_of_mem _ hy))
    have goal := Nat.mul_le_mul head rest
    simp only [prod, List.length_cons, List.foldr_cons, Nat.pow_succ] at goal ⊢
    simpa only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using goal
end SparseNanochat
#print axioms SparseNanochat.gatheredInputs
#print axioms SparseNanochat.trunk
#print axioms SparseNanochat.exactWrite
#print axioms SparseNanochat.skippedMomentum
#print axioms SparseNanochat.targetInflation
#print axioms SparseNanochat.neededMargin
#print axioms SparseNanochat.retained
#print axioms SparseNanochat.l1
#print axioms SparseNanochat.hiddenCompetitor
#print axioms SparseNanochat.directionFlip
#print axioms SparseNanochat.oppositeGradient
#print axioms SparseNanochat.reversedRanking
#print axioms SparseNanochat.alignedRanking
#print axioms SparseNanochat.headDelta
#print axioms SparseNanochat.tableDelta
#print axioms SparseNanochat.deadline
#print axioms SparseNanochat.stepBreakEven
#print axioms SparseNanochat.pairUniform
#print axioms SparseNanochat.preserveWinner
#print axioms SparseNanochat.certifyWinner
#print axioms SparseNanochat.included
#print axioms SparseNanochat.blockRetention

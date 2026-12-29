import Std

/-!
# Nanochat predictive boundary factorization (PBF), experiments 07–09

Check with Lean 4.19.0 using the command `lean PBFHistory.lean`.
The only import is Std. No dataset, network access or external solver is
needed. Public theorems print their logical dependencies for review.

## Reading order

* Capacity.experiment09. Given the reported scaling and penalty, the direct
  share of the 296 old continuous columns in the 512-coordinate ridge fit
  is below 9.771 effective degrees, versus 150 in the 32-coordinate fit.
  This is a bound on the trace contribution of a specified column block.
  It is not a bound on retained information. The two fits need not give
  the old features the same treatment.
* Ridge.likelihood_order. A constructive counterexample to the inference
  that worse loss after a fixed-trace expansion means useless new features.
  Two independent signs predict binary log-odds. At fixed trace the new fit
  is worse. A separately regularized correction improves likelihood. The
  best squared-error correction among the two tested can hurt likelihood.
* Work.replay_difference and Budget.no_block_length. With 119 keys removed,
  the specified dense eight-slope vocabulary correction already costs more
  multiplications per token than it can save. A static bucket cache has a
  different cost. Budget.replay_schedule charges one same-target schedule.
  These are conditional operation counts, never wall-clock predictions.
* Features.exists_iff and Features.oracle. Exact reconstruction and nested
  feature sets. An unconstrained wider function can ignore extra inputs.
* Recall.exact_bits and Uniform.necessary_bits. Exact and average limits
  when earlier IDs themselves must be recalled. The latter uses the finite
  arithmetic–geometric mean inequality proved in this file.
* Likelihood.sharp and Likelihood.recovery_iff. Tight likelihood bounds for
  paired examples that a representation cannot distinguish well enough.
* Evidence.late09. Consequences of the rounded table, assuming its inputs.
  Nothing here authenticates files or estimates confidence intervals.

## Mathematical scope

All likelihood comparisons use integer ratios with denominators cleared.
Interpreting them as ordered negative log likelihoods uses the product rule
and monotonicity of the real logarithm outside Lean. The same convention
applies to the numerical illustrations below. Linear algebra uses exact
integers with rational rescaling. There is no claim of bitwise identity
with a floating-point solver. No theorem postulates the success or failure
of a new checkpoint or learns a distribution from the reported averages.

## Experiment inputs

07, How long does a fixed nanochat history vector help prediction?, pp. 2–3, 6–8.
08, Reading a fixed history vector, pp. 1, 3–6.
09, Nanochat | History coordinates and prediction, pp. 1–8.
The counts specialize the same four-layer, width-256 dense accounting as
the earlier HistoryReadout study. The new results are self-contained.
-/

/-!
# How much of the ridge trace can the old features retain?

Write X for the standardized penalized design AFTER projecting out the
nine unpenalized buckets. For a rational instance clear denominators:
A = s X, L = s² λ, and (A Aᵀ + L I)bⱼ = D aⱼ with D > 0.
Here aⱼ is column j of A. The direct contribution to the penalized
trace is hⱼ / D = aⱼᵀ bⱼ / D. Summing these over columns gives the
trace by expanding the diagonal. All arithmetic below uses exact Int.
We assume the normal equations for supplied solutions, not a matrix
inverse routine, or any measured entries in the experimental design.
-/
namespace PBF.Capacity
set_option autoImplicit false
set_option maxHeartbeats 1200000

variable {I J : Type}

private def tot (xs : List I) (f : I → Int) := (xs.map f).sum

private theorem add_tot (xs : List I) (f g : I → Int) :
    tot xs (fun i => f i + g i) = tot xs f + tot xs g := by
  induction xs with
  | nil => simp [tot]
  | cons i xs ih =>
    simp only [tot, List.map_cons, List.sum_cons] at *
    omega

private theorem mul_tot (xs : List I) (k : Int) (f : I → Int) :
    tot xs (fun i => k * f i) = k * tot xs f := by
  induction xs with
  | nil => simp [tot]
  | cons i xs ih =>
    simp only [tot, List.map_cons, List.sum_cons] at *
    rw [ih, Int.mul_add]

private theorem swap_tot (xs : List I) (ys : List J) (f : I → J → Int) :
    tot xs (fun i => tot ys (f i)) = tot ys (fun j => tot xs (fun i => f i j)) := by
  induction xs with
  | nil =>
    simp only [tot, List.map_nil, List.sum_nil]
    induction ys with
    | nil => rfl
    | cons j ys ih => simpa using ih
  | cons i xs ih =>
    change tot ys (f i) + tot xs (fun i => tot ys (f i)) =
      tot ys (fun j => f i j + tot xs (fun i => f i j))
    rw [ih, add_tot]

private theorem tot_le (xs : List I) (f g : I → Int)
    (h : ∀ i ∈ xs, f i ≤ g i) : tot xs f ≤ tot xs g := by
  induction xs with
  | nil => exact Int.le_refl _
  | cons i xs ih =>
    have hi := h i (by simp)
    have ht := ih (fun k hk => h k (by simp [hk]))
    simp only [tot, List.map_cons, List.sum_cons] at *
    omega

private theorem sq_nn (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have z : 0 ≤ -x := by omega
    simpa only [Int.neg_mul_neg] using Int.mul_nonneg z z

def dot (xs : List I) (a b : I → Int) := tot xs (fun i => a i * b i)

private theorem norm_nn (xs : List I) (a : I → Int) : 0 ≤ dot xs a a := by
  induction xs with
  | nil => exact Int.le_refl _
  | cons i xs ih =>
    change 0 ≤ a i * a i + dot xs a a
    exact Int.add_nonneg (sq_nn _) ih

private theorem coordinate_le (ys : List J) (a : J → Int)
    {j : J} (hj : j ∈ ys) : a j * a j ≤ dot ys a a := by
  induction ys with
  | nil => simp at hj
  | cons k ys ih =>
    change a j * a j ≤ a k * a k + dot ys a a
    rcases List.mem_cons.mp hj with e | m
    · subst k
      have := norm_nn ys a
      omega
    · have := ih m
      have := sq_nn (a k)
      omega

/-- A is indexed as a list of columns. This is the dual ridge equation
for an arbitrary right hand side D a, restricted to the given rows. -/
def Normal (rows : List I) (cols : List J) (A : J → I → Int) (a b : I → Int)
    (L D : Int) : Prop :=
  ∀ i ∈ rows, tot cols (fun k => A k i * dot rows (A k) b) + L * b i = D * a i

/-- Dot the normal equation with b. -/
theorem energy (rows : List I) (cols : List J) (A : J → I → Int)
    (a b : I → Int) (L D : Int) (eq : Normal rows cols A a b L D) :
    let c := fun k => dot rows (A k) b
    dot cols c c + L * dot rows b b = D * dot rows a b := by
  let z := fun i => tot cols (fun k => A k i * dot rows (A k) b)
  have ht : tot rows (fun i => b i * (z i + L*b i)) =
      tot rows (fun i => b i * (D*a i)) := by
    apply congrArg List.sum
    apply List.map_congr_left
    intro i hi
    rw [show z i + L * b i = D * a i from eq i hi]
  have gram : tot rows (fun i => b i * z i) =
      tot cols (fun k => dot rows (A k) b * dot rows (A k) b) := by
    unfold z
    simp only [← mul_tot]
    rw [swap_tot]
    apply congrArg (tot cols)
    funext k
    change tot rows (fun i => b i * (A k i * dot rows (A k) b)) =
      dot rows (A k) b * tot rows (fun i => A k i * b i)
    rw [← mul_tot]
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  simp only [Int.mul_add, add_tot] at ht
  rw [gram] at ht
  dsimp only
  unfold dot at ht ⊢
  simp only [← mul_tot, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at ht ⊢
  exact ht

private theorem cs_step (p q x y : Int) :
    p*q*(x*y) + p*q*(x*y) ≤ p*p*(x*x) + q*q*(y*y) := by
  have h := sq_nn (p*x-q*y)
  simp only [Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at h ⊢
  omega

/-- Cauchy-Schwarz using any positive upper bound on the norm squared. -/
theorem cauchy (rows : List I) (a b : I → Int) (u : Int) (hu : 0 < u)
    (ha : dot rows a a ≤ u) : dot rows a b * dot rows a b ≤ u * dot rows b b := by
  let h := dot rows a b
  have t := tot_le rows _ _ (fun i _ => cs_step h u (a i) (b i))
  simp only [add_tot, mul_tot] at t
  change h*u*h + h*u*h ≤ h*h*dot rows a a + u*u*dot rows b b at t
  have s := Int.mul_le_mul_of_nonneg_left ha (sq_nn h)
  apply Int.le_of_mul_le_mul_left (a := u) _ hu
  change u*(h*h) ≤ u*(u*dot rows b b)
  simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at t s ⊢
  omega

/-- The j-th column's own square is one summand of ‖Aᵀbⱼ‖².
Keeping it yields the stronger bound hⱼ / D ≤ u / (L + u). -/
theorem one_column (rows : List I) (cols : List J) (A : J → I → Int)
    (j : J) (hj : j ∈ cols) (b : I → Int) (L D u : Int)
    (hL : 0 < L) (hD : 0 < D) (hu : 0 < u)
    (ha : dot rows (A j) (A j) ≤ u) (eq : Normal rows cols A (A j) b L D) :
    0 ≤ dot rows (A j) b ∧ (L+u)*dot rows (A j) b ≤ u*D := by
  let h := dot rows (A j) b
  let c := fun k => dot rows (A k) b
  have e : dot cols c c + L * dot rows b b = D * h := energy rows cols A (A j) b L D eq
  have k : h*h ≤ dot cols c c := coordinate_le cols c hj
  have bound : h*h + L * dot rows b b ≤ D * h := by omega
  have hn : 0 ≤ h := by
    apply Int.le_of_mul_le_mul_left (a := D) _ hD
    rw [Int.mul_zero]
    have t := Int.mul_nonneg (Int.le_of_lt hL) (norm_nn rows b)
    have := sq_nn h
    omega
  refine ⟨hn, ?_⟩
  change (L+u)*h ≤ u*D
  by_cases hz : h = 0
  · rw [hz, Int.mul_zero]
    exact Int.le_of_lt (Int.mul_pos hu hD)
  have cs : h*h ≤ u * dot rows b b := cauchy rows (A j) b u hu ha
  have t := Int.mul_le_mul_of_nonneg_left cs (Int.le_of_lt hL)
  have r := Int.mul_le_mul_of_nonneg_left bound (Int.le_of_lt hu)
  apply Int.le_of_mul_le_mul_left (a := h) _ (by omega)
  simp only [Int.mul_add, Int.add_mul, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at t r ⊢
  omega

/-- Numerator of a selected column block's contribution. B maps every
column to its scaled dual solution. Lists of indices must represent the
desired multiplicities. For the actual design each index occurs once. -/
def block (rows : List I) (old : List J) (A B : J → I → Int) :=
  tot old (fun j => dot rows (A j) (B j))

theorem trace_identity (rows : List I) (old : List J) (A B : J → I → Int) :
    block rows old A B =
    (rows.map (fun i => (old.map (fun j => A j i * B j i)).sum)).sum :=
  swap_tot old rows (fun j i => A j i * B j i)

theorem block_bound (rows : List I) (cols old : List J) (A B : J → I → Int)
    (L D u : Int) (hL : 0 < L) (hD : 0 < D) (hu : 0 < u)
    (inc : ∀ j ∈ old, j ∈ cols)
    (ha : ∀ j ∈ old, dot rows (A j) (A j) ≤ u)
    (eq : ∀ j ∈ old, Normal rows cols A (A j) (B j) L D) :
    0 ≤ block rows old A B ∧
    (L+u)*block rows old A B ≤ (old.length : Int) * (u*D) := by
  induction old with
  | nil => simp [block, tot]
  | cons j old ih =>
    obtain ⟨hn,hb⟩ := ih (fun k hk => inc k (by simp [hk]))
      (fun k hk => ha k (by simp [hk])) (fun k hk => eq k (by simp [hk]))
    obtain ⟨hp,hq⟩ := one_column rows cols A j (inc j (by simp)) (B j) L D u hL hD hu
      (ha j (by simp)) (eq j (by simp))
    change 0 ≤ dot rows (A j) (B j) + block rows old A B ∧
      (L+u)*(dot rows (A j) (B j) + block rows old A B) ≤
        ((j::old).length : Int) * (u*D)
    simp only [List.length_cons, Int.natCast_add, Int.natCast_one, Int.add_mul,
      Int.one_mul, Int.mul_add] at hb hq ⊢
    omega

/-- Experiment 09, conditional on 296 original continuous columns being
retained, 65,536 calibration rows, each residualized column having
squared length ≤ 65,536 before integer scaling, and unnormalized Gram
penalty at least 1,919,980. The printed final λ was 1,919,981 rounded.
s2 denotes the positive squared design scale. The new direct contribution
of those 296 columns is strictly below 9.771, compared to the reported
150 for the entire narrow penalized fit. No bound on predictive information,
individual signal attenuation or recoverable NLL follows from this trace.
-/
theorem experiment09 (rows : List I) (cols old : List J) (A B : J → I → Int)
    (L D s2 : Int) (hs : 0 < s2) (hD : 0 < D) (penalty : 1919980 * s2 ≤ L)
    (count : old.length = 296) (inc : ∀ j ∈ old, j ∈ cols)
    (norm : ∀ j ∈ old, dot rows (A j) (A j) ≤ 65536*s2)
    (eq : ∀ j ∈ old, Normal rows cols A (A j) (B j) L D) :
    0 ≤ block rows old A B ∧
    1985516 * block rows old A B ≤ 19398656 * D ∧
    1000 * block rows old A B < 9771 * D := by
  obtain ⟨nn, ub⟩ := block_bound rows cols old A B L D (65536*s2)
    (by omega) hD (by omega) inc norm eq
  rw [count] at ub
  have lo := Int.mul_le_mul_of_nonneg_right
    (show 1985516*s2 ≤ L+65536*s2 by omega) nn
  have ratio : 1985516 * block rows old A B ≤ 19398656 * D := by
    apply Int.le_of_mul_le_mul_left (a := s2) _ hs
    have z := Int.le_trans lo ub
    rw [Int.mul_assoc, Int.mul_assoc 65536] at z
    rw [Int.mul_left_comm s2 1985516, Int.mul_left_comm s2 19398656]
    omega
  exact ⟨nn, ratio, by omega⟩

#print axioms energy
#print axioms cauchy
#print axioms one_column
#print axioms trace_identity
#print axioms block_bound
#print axioms experiment09
end PBF.Capacity

/-!
# Fixed effective degrees of freedom can conceal useful coordinates

A population of four equally likely histories with features x,z in {-1,+1}.
Each column has mean zero and mean square one. Both fits use the same target
4a x + 4b z. The common intercept is fixed at zero. These are squared errors
for one output, e.g. a logit correction. A separate section checks exact
likelihood ratios for a binary prediction task.

Use integer numerators. For arbitrary rational target coefficients A,B and
trial weights u,v, choose a common positive denominator D for A/4,B/4,u,v.
Then a=D*A/4, b=D*B/4 and the trial weights below are also multiplied by D.
Every squared-error objective scales by D². No gridding of the candidate solutions is needed.
-/
namespace PBF.Ridge
set_option autoImplicit false

def sq (u : Int) := u * u
def twice (u : Int) := u + u
def four (u : Int) := twice (twice u)

theorem sq_nonnegative (u : Int) : 0 ≤ sq u := by
  unfold sq
  by_cases h : 0 ≤ u
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -u := by omega
    have hp := Int.mul_nonneg hn hn
    simpa only [Int.neg_mul, Int.mul_neg, Int.neg_neg] using hp

/-- Mean squared error of predicting u*x + v*z. -/
def mse (a b u v : Int) := sq (four a - u) + sq (four b - v)

def err (a b u v x z : Int) :=
  sq ((four a * x + four b * z) - (u*x + v*z))

theorem four_rows (a b u v : Int) :
    err a b u v 1 1 + err a b u v 1 (-1) +
    err a b u v (-1) 1 + err a b u v (-1) (-1) = 4 * mse a b u v := by
  simp only [err, mse, Int.mul_one, Int.one_mul, Int.mul_neg, sq, Int.mul_sub, Int.sub_mul,
    Int.mul_add, Int.add_mul, Int.neg_mul, Int.neg_neg, Int.mul_comm]
  omega

/-- Ridge penalties on mean squared error. For a sum-of-squares objective
over these four rows the corresponding penalties would be 4 and 12. -/
def narrow (a b u : Int) := mse a b u 0 + sq u
def wide (a b u v : Int) := mse a b u v + 3 * (sq u + sq v)
def tailFit (a b v : Int) := mse a b (twice a) v + sq v

def tailFit3 (a b v : Int) := mse a b (twice a) v + 3 * sq v

/-- Completing the squares gives the *exact* cost of any deviation. -/
theorem complete (a b u v : Int) :
    narrow a b u = narrow a b (twice a) + 2 * sq (u - twice a) ∧
    wide a b u v = wide a b a b + 4 * (sq (u-a) + sq (v-b)) ∧
    tailFit a b v = tailFit a b (twice b) + 2 * sq (v - twice b) ∧
    tailFit3 a b v = tailFit3 a b b + 4 * sq (v - b) := by
  simp only [narrow, wide, tailFit, tailFit3, mse, sq, four, twice, Int.mul_sub, Int.sub_mul,
    Int.mul_add, Int.add_mul, Int.zero_mul, Int.mul_zero, Int.mul_comm]
  omega

/-- Trace times four in the orthogonal feature basis. Columns of the
two response maps are the fitted weights for targets 4x and 4z. For
narrow, the unused coordinate is fixed to zero. -/
def narrowMap (a _b : Int) := (twice a, (0 : Int))
def wideMap (a b : Int) := (a,b)
def trace4 (f : Int → Int → Int × Int) := (f 1 0).1 + (f 0 1).2

theorem equal_trace :
    trace4 narrowMap = 2 ∧ trace4 wideMap = 2 := by decide

theorem minima (a b u v : Int) :
    narrow a b (narrowMap a b).1 ≤ narrow a b u ∧
    wide a b (wideMap a b).1 (wideMap a b).2 ≤ wide a b u v ∧
    tailFit a b (twice b) ≤ tailFit a b v ∧
    tailFit3 a b b ≤ tailFit3 a b v := by
  simp only [narrowMap, wideMap]
  have eqs := complete a b u v
  have h₁ := sq_nonnegative (u - twice a)
  have h₂ := sq_nonnegative (u - a)
  have h₃ := sq_nonnegative (v - b)
  have h₄ := sq_nonnegative (v - twice b)
  omega

/-- For the same loss, the ridge optimum at fixed effective df does
worse exactly when the new feature carries less than 5/12 of nonzero
target energy. This applies even when that feature is informative. -/
theorem reversal (a b : Int) :
    mse a b (twice a) 0 < mse a b a b ↔
    12 * sq (four b) < 5 * (sq (four a) + sq (four b)) := by
  simp only [mse, sq, four, twice, Int.mul_sub, Int.sub_mul,
    Int.mul_add, Int.add_mul, Int.zero_mul, Int.mul_zero, Int.mul_comm]
  omega

theorem residual_gain (a b : Int) :
    mse a b (twice a) 0 = mse a b (twice a) (twice b) + 12 * sq b := by
  simp only [mse, sq, four, twice, Int.mul_sub, Int.sub_mul,
    Int.mul_add, Int.add_mul, Int.zero_mul, Int.mul_zero, Int.mul_comm]
  omega

/-- Even an unrestricted predictor that sees x alone must use a single
value p for x=1 and a single value q for x=-1. By contrast a model
observing x,z can hit all four responses exactly. -/
theorem signal (a b p q : Int) :
    4 * sq (four b) ≤
      sq (four a + four b - p) + sq (four a - four b - p) +
      sq (-four a + four b - q) + sq (-four a - four b - q) ∧
    mse a b (four a) (four b) = 0 := by
  have h₁ := sq_nonnegative (four a - p)
  have h₂ := sq_nonnegative (-four a - q)
  simp only [mse, sq, Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_comm] at *
  omega

/-- Squared error after fitting. Same direction of change in both worlds.
The tail fit has its own penalty and no fixed joint trace constraint. -/
theorem useful_and_useless :
    (mse 2 1 4 0 = 32 ∧ mse 2 1 2 1 = 45 ∧
     mse 2 1 4 2 = 20 ∧ mse 2 1 4 1 = 25) ∧
    (mse 2 0 4 0 = 16 ∧ mse 2 0 2 0 = 36 ∧ mse 2 0 8 0 = 0) := by decide

#print axioms sq_nonnegative
#print axioms four_rows
#print axioms complete
#print axioms minima
#print axioms equal_trace
#print axioms reversal
#print axioms residual_gain
#print axioms signal
#print axioms useful_and_useless

/-!
## Binary prediction with the same feature matrix and same fitted weights

Use scores in base-2 log-odds units. At score s the binary probabilities
are proportional to 2^max(s,0) and 2^max(-s,0). The population is exact:
conditional on x,z the class probabilities are generated by score 8x+4z.
A multiplicity of 4097*17 per history clears both denominators. We
compare likelihood products by integer cross multiplication on these
four weighted rows. The interpretation as *smaller expected NLL* uses
the ordinary product rule and strict monotonicity of log, external to
this Std-only proof. No floating point calculations enter the theorem.

For orientation, the mean NLLs in nats on this constructed population are
approximately 0.142510 for (4,0), 0.282265 for (2,1), 0.135860 for (4,1)
and 0.160605 for (4,2). Only their exact likelihood order is certified.
-/
def pos (s : Int) : Nat := 2 ^ s.toNat
def neg (s : Int) : Nat := 2 ^ (-s).toNat
def truth (x z : Int) := four 2 * x + four 1 * z
def mult (x z : Int) : Nat := if x = z then 17 else 4097
def yes (x z : Int) := mult x z * pos (truth x z)
def no (x z : Int) := mult x z * neg (truth x z)

theorem same_mass :
    yes 1 1 + no 1 1 = 69649 ∧ yes 1 (-1) + no 1 (-1) = 69649 ∧
    yes (-1) 1 + no (-1) 1 = 69649 ∧ yes (-1) (-1) + no (-1) (-1) = 69649 ∧
    yes 1 1 * no 1 (-1) > yes 1 (-1) * no 1 1 := by decide

def product4 (f : Int → Int → Nat) :=
  f 1 1 * f 1 (-1) * f (-1) 1 * f (-1) (-1)

def numerator (u v : Int) := product4 fun x z =>
  let s := u*x + v*z
  pos s ^ yes x z * neg s ^ no x z

def denominator (u v : Int) := product4 fun x z =>
  let s := u*x + v*z
  (pos s + neg s) ^ (yes x z + no x z)

def preferred (u v r s : Int) : Bool :=
  decide (0 < denominator u v ∧ 0 < denominator r s ∧
          numerator u v * denominator r s > numerator r s * denominator u v)

set_option exponentiation.threshold 1000000 in
/-- The equal-trace wide fit loses to narrow. Freezing narrow and
fitting the extra coordinate at penalty 3 improves likelihood. Penalty 1
has *lower squared logit error* than penalty 3 but worse likelihood. -/
theorem likelihood_order :
    preferred 8 4 4 1 = true ∧ preferred 4 1 4 0 = true ∧
    preferred 4 0 2 1 = true ∧ preferred 4 0 4 2 = true ∧
    mse 2 1 4 2 < mse 2 1 4 1 := by decide

#print axioms same_mass
#print axioms likelihood_order
end PBF.Ridge

/-!
# PBF 09. Forward multiplication counts for the stated implementation

A head adds a separate dense correction to a 32,768-way output. The bilinear
implementation contracts the history once per block against one bias vector
and eight local slopes. Each prediction then uses eight local coordinates.
The static implementation caches one 32-coordinate projection per distinct
bucket. Both use direct dense products. Intercepts, additions, preparation of
coordinates, extra replay passes, memory traffic and backward passes cost
nothing in this accounting. Counts describe these factorizations only.

Deleting one key/value position for a query saves a query-key dot product and
a weighted sum across width 256 in each of four layers. The calculation credits
the full savings for every omitted position at every query. The variable h
counts omitted attention positions, not the length of the compressed prefix.
-/

namespace PBF.Work

def removed (h t : Nat) : Nat := 2 * 4 * 256 * h * t

def bilinear (r t : Nat) : Nat := 32768 * (r * (1 + 8) + t * 8)

def staticCost (b : Nat) : Nat := 32768 * (32 * b)

/-- In a block of 32 predictions, each omitted position saves two
multiplications per vocabulary entry in equivalent arithmetic work. -/
theorem removed32 (h : Nat) : removed h 32 = 32768 * (2 * h) := by
  unfold removed
  omega

/-- For arbitrary r the integer test handles even and odd ranks. -/
theorem bilinear_threshold (r h : Nat) :
    (bilinear r 32 < removed h 32 ↔ 9 * r + 256 < 2 * h) ∧
    (bilinear r 32 = removed h 32 ↔ 9 * r + 256 = 2 * h) := by
  rw [removed32]
  unfold bilinear
  omega

/-- The static threshold counts distinct buckets actually evaluated. -/
theorem static_threshold (b h : Nat) :
    (staticCost b < removed h 32 ↔ 16 * b < h) ∧
    (staticCost b = removed h 32 ↔ 16 * b = h) := by
  rw [removed32]
  unfold staticCost
  omega

/-- Exact ties. Strict savings require at least one extra omitted position.
Seven buckets correspond to one at position 1 and two for each later band
through position 32. -/
theorem break_even :
    bilinear 32 32 = removed 272 32 ∧
    bilinear 64 32 = removed 416 32 ∧
    bilinear 128 32 = removed 704 32 ∧
    bilinear 512 32 = removed 2432 32 ∧
    staticCost 7 = removed 112 32 := by decide

theorem head_counts :
    bilinear 32 32 = 17825792 ∧ bilinear 64 32 = 27262976 ∧
    bilinear 128 32 = 46137344 ∧ bilinear 512 32 = 159383552 ∧
    staticCost 7 = 7340032 := by decide

/-- Even crediting all 128 positions cannot pay for a rank of at least 32.
The actual length difference is 128 minus (BOS plus eight) = 119. -/
theorem bilinear_deficit (r h : Nat) (hr : 32 ≤ r) (hh : h ≤ 128) :
    removed h 32 < bilinear r 32 := by
  unfold removed bilinear
  omega

theorem replay_difference :
    removed (128 - (1 + 8)) 32 = 7798784 ∧
    bilinear 32 32 = removed 119 32 + 10027008 ∧
    staticCost 7 + 458752 = removed 119 32 := by decide

/-!
## Same-target pretraining forward pass

Each of n positions still pays for Q,K,V,O, a d-to-4d-to-d MLP and the
full vocabulary projection. Causal query-key and value products use the
lower triangle, including its diagonal. This is a model of counted forward
multiplications, not a runtime bound. We set n = 128 + 31 = 159 to score
the same training targets through the 32nd continuation prediction.
-/

def dense (n : Nat) : Nat :=
  n * (4 * (4 * 256 * 256 + 2 * 256 * (4 * 256)) + 256 * 32768)

def attention (n : Nat) : Nat :=
  2 * 4 * 256 * (n * (n + 1) / 2)

def full (n : Nat) : Nat := dense n + attention n

theorem full_counts :
    dense 159 = 1833959424 ∧ attention 159 = 26050560 ∧
    full 159 = 1860009984 ∧ 352 * full 159 = 357 * dense 159 := by decide

/-- Even a free replacement of *all* triangular attention leaves a ratio
of at most 357/352 between original and replacement multiplication counts.
The premise states the required cost floor, allowing any other work. -/
theorem same_target_ceiling (replacement : Nat) (kept : dense 159 ≤ replacement) :
    352 * full 159 ≤ 357 * replacement := by
  rw [full_counts.2.2.2]
  exact Nat.mul_le_mul_left 357 kept

/-- Removing only the replay gap gives 477/475 at best for a free head.
With all seven static buckets it gives 8109/8107 before uncounted costs. -/
theorem replay_ceiling (replacement : Nat)
    (kept : full 159 ≤ replacement + removed 119 32) :
    475 * full 159 ≤ 477 * replacement := by
  have h := full_counts.2.2.1
  have h' : removed 119 32 = 7798784 := by decide
  omega

theorem static_seven_ceiling (replacement : Nat)
    (kept : full 159 + staticCost 7 ≤ replacement + removed 119 32) :
    8107 * full 159 ≤ 8109 * replacement := by
  have h := full_counts.2.2.1
  have h' := replay_difference.2.2
  omega

#print axioms removed32
#print axioms bilinear_threshold
#print axioms static_threshold
#print axioms break_even
#print axioms head_counts
#print axioms bilinear_deficit
#print axioms replay_difference
#print axioms full_counts
#print axioms same_target_ceiling
#print axioms replay_ceiling
#print axioms static_seven_ceiling

end PBF.Work

namespace PBF.Budget
/-!
## Can a longer prediction block amortize the correction?

The arithmetic is deliberately favorable to the correction. Every local
query saves all 119 omitted keys in all four layers. The head first contracts
the remote state once. The remaining eight local slopes act on 32,768 outputs
at each step. Remote state construction and replay preparation are free here.
-/
theorem no_block_length (t r : Nat) (ht : 0 < t) :
    2*4*256*119*t < 32768 * (r*(1+8) + t*8) := by omega

/-- In the same idealized multiply model, an exact condition even when
one can choose the block length. The remote contraction is a one-time cost.
The per-step margin must be strictly positive. -/
theorem some_block (savedPerStep localCost setup : Nat) :
    (∃ t : Nat, 0 < t ∧ setup + t*localCost < t*savedPerStep) ↔
      localCost < savedPerStep := by
  constructor
  · rintro ⟨t, _, h⟩
    apply Classical.byContradiction
    intro wrong
    have hle := Nat.mul_le_mul_left t (show savedPerStep ≤ localCost by omega)
    omega
  · intro h
    refine ⟨setup+1, by omega, ?_⟩
    have hle := Nat.mul_le_mul_left (setup+1) (show localCost + 1 ≤ savedPerStep by omega)
    rw [Nat.mul_add, Nat.mul_one] at hle
    omega

/-- Preserving earlier training targets explicitly. A full pass scores
159 targets. To keep all earlier labels, reuse a full-context prefix of
127 rows (predicting through history token 127) and run 40 local rows
(BOS, eight replay tokens, 31 continuation tokens). Last 32 local rows
supply the continuation scores. Remote summary uses the first 120 states.
Each implementation projects 159 outputs. This is one schedule, not a
lower bound for all possible schedules. -/
def trunk (n : Nat) := 4 * (n*12*256*256 + 256*n*(n+1))
def allTargets := trunk 159 + 159*256*32768
def splitTargets := trunk 127 + trunk 40 + 159*256*32768

theorem replay_schedule (extra : Nat) :
    allTargets = 1860009984 ∧
    splitTargets = allTargets + 17440768 ∧
    allTargets < splitTargets + extra := by
  have e : allTargets = 1860009984 ∧ splitTargets = allTargets + 17440768 := by decide
  omega

/-- A necessary context size for even 10% fewer forward multiplies by
changing only attention mixing, keeping all projections and dense layers.
This is an all-long-layer upper bound on the work that can be removed. -/
def fixedRow := 4*12*256*256 + 256*32768
def minWork (n : Nat) := n*fixedRow
def allLong (n : Nat) := n*(fixedRow + 1024*(n+1))

theorem ten_percent_possible_if_free (n : Nat) (hn : n > 0) :
    10*minWork n ≤ 9*allLong n ↔ 1251 ≤ n := by
  unfold minWork allLong
  rw [Nat.mul_left_comm 10 n, Nat.mul_left_comm 9 n, Nat.mul_le_mul_left_iff hn]
  unfold fixedRow
  omega

#print axioms no_block_length
#print axioms some_block
#print axioms replay_schedule
#print axioms ten_percent_possible_if_free
end PBF.Budget

/-!
# Fixed history, changing local state

The input α can be a history/prefix pair. The observable can be (summary,
local state, bucket, replay logits). The target can be the full next-token
distribution, or the required logit correction modulo additive constants.
Choose the target and observable consistently. These are existence results
for unrestricted functions, with no continuity or sample-size assumption.
-/
namespace PBF.Features
set_option autoImplicit false
variable {α σ τ γ : Type}

def Sufficient (view : α → σ) (target : α → γ) : Prop :=
  ∀ a b, view a = view b → target a = target b

def Reads (view : α → σ) (target : α → γ) : Prop :=
  ∃ read : σ → γ, ∀ a, read (view a) = target a

/-- Exact necessary and sufficient condition. A default handles unreachable inputs. -/
theorem exists_iff (view : α → σ) (target : α → γ) (defaultValue : γ) :
    Reads view target ↔ Sufficient view target := by
  constructor
  · rintro ⟨read, ok⟩ a b hab
    rw [← ok a, ← ok b, hab]
  · intro consistent
    classical
    let read := fun s =>
      if h : ∃ a, view a = s then target (Classical.choose h) else defaultValue
    refine ⟨read, ?_⟩
    intro a
    have h : ∃ x, view x = view a := ⟨a, rfl⟩
    simp only [read, dif_pos h]
    exact consistent _ _ (Classical.choose_spec h)

/-- If the same summary feeds every prefix, the test has to hold at every
reachable prefix. One distinguishing prefix suffices to refute exact reconstruction. -/
theorem one_bad_prefix (remote : α → σ) (predict : α → τ → γ)
    (a b : α) (t : τ) (same : remote a = remote b)
    (diff : predict a t ≠ predict b t) :
    ¬ ∃ read : σ → τ → γ, ∀ h p, read (remote h) p = predict h p := by
  rintro ⟨read, ok⟩
  apply diff
  rw [← ok a t, ← ok b t, same]

/-- Every old prediction can be matched pointwise at greater width.
Consequently every score that depends only on predictions is attainable.
No optimization or generalization guarantee for the actual fitting rule. -/
theorem embed (old : α → σ) (wide : α → τ) (project : τ → σ)
    (keep : ∀ a, project (wide a) = old a) (head : σ → γ) :
    ∃ ext : τ → γ, (fun a => ext (wide a)) = (fun a => head (old a)) := by
  exact ⟨fun z => head (project z), funext fun a => congrArg head (keep a)⟩

/-- If the best wide prediction is attained, it is at least as good as
any narrow decoder, for any scalar loss with this order, including NLL.
No optimizer, measure, or real analysis is assumed. -/
theorem oracle (old : α → σ) (wide : α → τ) (project : τ → σ)
    (keep : ∀ a, project (wide a) = old a)
    {L : Type} [LE L] (loss : (α → γ) → L) (best : τ → γ)
    (optimal : ∀ h : τ → γ, loss (fun a => best (wide a)) ≤ loss (fun a => h (wide a)))
    (head : σ → γ) :
    loss (fun a => best (wide a)) ≤ loss (fun a => head (old a)) := by
  obtain ⟨ext, same⟩ := embed old wide project keep head
  have h := optimal ext
  rw [same] at h
  exact h

/-- A two-bit history. Retaining its first bit can either be lossless or
destroy the answer. The local prefix can be identical in both histories. -/
theorem opposites :
    Reads (Prod.fst : Bool × Bool → Bool) Prod.fst ∧
    ¬ Reads (Prod.fst : Bool × Bool → Bool) Prod.snd ∧
    Reads (id : Bool × Bool → Bool × Bool) Prod.snd := by
  refine ⟨⟨id, fun _ => rfl⟩, ?_, ⟨Prod.snd, fun _ => rfl⟩⟩
  rintro ⟨read, ok⟩
  have h := (ok (false, false)).symm.trans (ok (false, true))
  contradiction

/-- A balanced four-row centered score matrix with columns ±m and ±1
on independent signs has diagonal Gram with entries 4m² and 4. A leading
component can retain arbitrarily close to 100% of the squared energy
while missing the second bit. This is a toy model for unscaled output scores. Input PCA after
column standardization is a different operation. -/
def signedRows (m : Int) : List (Int × Int) :=
  [(m,1), (m,-1), (-m,1), (-m,-1)]

theorem centered_gram (m : Int) :
    ((signedRows m).map Prod.fst).sum = 0 ∧
    ((signedRows m).map Prod.snd).sum = 0 ∧
    ((signedRows m).map (fun p => p.1*p.2)).sum = 0 ∧
    ((signedRows m).map (fun p => p.1*p.1)).sum = 4*(m*m) ∧
    ((signedRows m).map (fun p => p.2*p.2)).sum = 4 := by
  simp [signedRows, Int.neg_mul, Int.mul_neg]
  omega

/-- The retained fraction m²/(m²+1) is at least m/(m+1). -/
theorem high_energy (m : Nat) (hm : 0 < m) :
    m*(m*m + 1) ≤ (m+1)*(m*m) := by
  have h : m ≤ m*m := by simpa using Nat.mul_le_mul_left m hm
  rw [Nat.mul_add, Nat.add_mul, Nat.one_mul, Nat.mul_one]
  omega

/-- For every m the first score is identical on two rows with opposite
second components. Even a nonlinear decoder of that score fails. -/
theorem omitted_bit (m : Int) :
    ¬ ∃ f : Int → Int, ∀ p ∈ signedRows m, f p.1 = p.2 := by
  rintro ⟨f, ok⟩
  have h : f m = 1 := ok (m,1) (by simp [signedRows])
  have k : f m = -1 := ok (m,-1) (by simp [signedRows])
  omega

/-- Within one bucket, a history-only offset plus a local-only offset
cannot realize the sign of a parity query. This is a logit difference
for two classes; ties are not strict wins. -/
theorem additive_impossible (u v : Bool → Int) :
    ¬ (0 < u false + v false ∧ u false + v true < 0 ∧
        u true + v false < 0 ∧ 0 < u true + v true) := by omega

def sign (b : Bool) : Int := if b then 1 else -1

theorem interaction_suffices (h x : Bool) :
    sign h * sign x = (if h = x then 1 else -1) := by
  cases h <;> cases x <;> decide

#print axioms exists_iff
#print axioms one_bad_prefix
#print axioms embed
#print axioms oracle
#print axioms opposites
#print axioms centered_gram
#print axioms high_energy
#print axioms omitted_bit
#print axioms additive_impossible
#print axioms interaction_suffices
end PBF.Features

/-!
# Finite-precision, worst-case recall

Hold the replay suffix fixed. A query identifies one of the remote IDs.
Every history must answer every such query exactly. Histories are integers
written in base V, restricted to [0,V^n). A code has at most 2^bits states.
The encoder and decoder can have arbitrary complexity. No other channel can
carry remote information. This is an adversarial task, with no assumption
that natural language or the frozen full model attains perfect recall.
-/
namespace PBF.Recall
set_option autoImplicit false

theorem pigeon (n m : Nat) (f : Nat → Nat)
    (range : ∀ i, i < n → f i < m)
    (inj : ∀ i j, i < n → j < n → f i = f j → i = j) : n ≤ m := by
  induction n generalizing m f with
  | zero => omega
  | succ n ih =>
    have last := range n (by omega)
    let g := fun i => if f i < f n then f i else f i - 1
    have skipped : ∀ i, i < n → f i ≠ f n := by
      intro i hi he
      have := inj i n (by omega) (by omega) he
      omega
    have rng : ∀ i, i < n → g i < m - 1 := by
      intro i hi
      have := range i (by omega)
      have := skipped i hi
      unfold g
      split <;> omega
    have one : ∀ i j, i < n → j < n → g i = g j → i = j := by
      intro i j hi hj eq
      apply inj i j (by omega) (by omega)
      have ei := skipped i hi
      have ej := skipped j hj
      unfold g at eq
      split at eq <;> split at eq <;> omega
    have := ih _ g rng one
    omega

def digit (V h j : Nat) := h / (V^j) % V

theorem digits_determine (V n : Nat) (pos : 0 < V) (a b : Nat)
    (ha : a < V^n) (hb : b < V^n)
    (same : ∀ j, j < n → digit V a j = digit V b j) : a = b := by
  induction n generalizing a b with
  | zero => simp only [Nat.pow_zero] at ha hb; omega
  | succ n ih =>
    have units : a % V = b % V := by simpa [digit] using same 0 (by omega)
    have rest : a / V = b / V := by
      rw [Nat.pow_succ] at ha hb
      apply ih _ _ ((Nat.div_lt_iff_lt_mul pos).mpr ha) ((Nat.div_lt_iff_lt_mul pos).mpr hb)
      intro j hj
      have h := same (j+1) (by omega)
      simpa only [digit, Nat.div_div_eq_div_mul, Nat.pow_succ'] using h
    have x := Nat.mod_add_div a V
    have y := Nat.mod_add_div b V
    rw [units, rest] at x
    omega

/-- The encoder can use any code in range and the reader gets the
requested position for free, even if that query must arrive later. -/
def recall (V n bits : Nat) : Prop :=
  ∃ (encode : Nat → Nat) (read : Nat → Nat → Nat),
    (∀ h, h < V^n → encode h < 2^bits) ∧
    ∀ h, h < V^n → ∀ j, j < n → read (encode h) j = digit V h j

theorem exact_bits (width n bits : Nat) :
    recall (2^width) n bits ↔ width*n ≤ bits := by
  constructor
  · rintro ⟨enc,read,bounds,ok⟩
    have inj : ∀ a b, a < (2^width)^n → b < (2^width)^n → enc a = enc b → a = b := by
      intro a b ha hb eq
      apply digits_determine _ _ (Nat.pow_pos (by decide)) a b ha hb
      intro j hj
      rw [← ok a ha j hj, ← ok b hb j hj, eq]
    have bound := pigeon _ _ enc bounds inj
    rw [← Nat.pow_mul, Nat.pow_le_pow_iff_right (by decide : 1 < 2)] at bound
    exact bound
  · intro enough
    refine ⟨id, digit (2^width), ?_, fun _ _ _ _ => rfl⟩
    intro h hh
    rw [← Nat.pow_mul] at hh
    exact Nat.lt_of_lt_of_le hh (Nat.pow_le_pow_right (by decide) enough)

/-- Positions 0..119 include a fixed BOS and 119 free tokens. The
vocabulary has 2^15 IDs. Treating *every* bit pattern as usable favors
the compressor. The positive direction means a raw bit code exists;
it says nothing about implementability by a PCA head. -/
theorem nanochat_bits (r : Nat) :
    (recall 32768 119 (32*r) ↔ 56 ≤ r) ∧
    (recall 32768 119 (16*r) ↔ 112 ≤ r) := by
  rw [show (32768 : Nat) = 2^15 by decide, exact_bits, exact_bits]
  omega

theorem rank32_cannot_recall :
    ¬ recall 32768 119 (32*32) ∧ ¬ recall 32768 119 (16*32) := by
  obtain ⟨a,b⟩ := nanochat_bits 32
  rw [a,b]
  decide

#print axioms pigeon
#print axioms digits_determine
#print axioms exact_bits
#print axioms nanochat_bits
#print axioms rank32_cannot_recall
end PBF.Recall

/-!
# A quantitative obstruction, including approximate collisions

Compare products of observed-token probabilities over the same samples.
Clear the COMMON denominator of these products. R, F, Q are the numerators
for reset, full and candidate. For 0 < R < F and 0 < Q, recovery ≥ a/b
(b > 0) has the exact product form F^a R^b ≤ Q^b R^a. Indeed, multiply
b log(Q/R) ≥ a log(F/R) through using the increasing exponential.
The kernel checks products; this real-log interpretation is external.

Consider two equally weighted histories, same local prefix, opposite binary
targets. The probability scale is 2d. The decoder assigns p/(2d) to token A
on the first history, q/(2d) to token B on the second. A common output
implies p+q ≤ 2d. If the two distributions differ in probability of A by
at most k/d, then p+q ≤ 2(d+k). The pair bound holds with arbitrary extra
vocabulary; it is attained by symmetric binary distributions.
-/
namespace PBF.Likelihood
set_option autoImplicit false
def gate (a b R F Q : Nat) : Prop := F^a * R^b ≤ Q^b * R^a

/-- Probability of A on the second history is z/(2d). Its correct
token B uses up q/(2d) of the same unit mass. -/
theorem separation (p q z d k : Nat) (budget : z + q ≤ 2*d)
    (close : p ≤ z + 2*k) : p + q ≤ 2*(d+k) := by omega

theorem pair_cap (p q n : Nat) (h : p + q ≤ 2*n) : p*q ≤ n*n := by
  have t := Nat.mul_le_mul h h
  have s : 2*(p*q) ≤ p*p + q*q := by
    rcases Nat.le_total p q with m | m
    · have v := Nat.mul_le_mul_left (q-p) m
      rw [Nat.sub_mul, Nat.sub_mul] at v
      have s₁ := Nat.mul_le_mul_right p m
      have s₂ := Nat.mul_le_mul_right q m
      rw [Nat.mul_comm q p] at v s₁
      omega
    · have v := Nat.mul_le_mul_left (p-q) m
      rw [Nat.sub_mul, Nat.sub_mul] at v
      have s₁ := Nat.mul_le_mul_right p m
      have s₂ := Nat.mul_le_mul_right q m
      rw [Nat.mul_comm q p] at v s₁
      omega
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm q p] at t
  have k : 2*n*(2*n) = 4*(n*n) := by
    rw [Nat.mul_mul_mul_comm, show 2*2 = 4 by rfl]
  rw [k] at t
  omega

/-- Exact equality of the two output distributions cannot beat uniform
reset in joint likelihood, even if the decoder is arbitrarily complex. -/
theorem collision_ceiling (p q d : Nat) (same : p+q ≤ 2*d) :
    p*q ≤ d*d := pair_cap p q d same

/-- Define the feasible binary pair directly, with two-sided bound on
the probability change. On the second history A has mass 2d-q.
The two inequalities say |p - (2d-q)| ≤ 2k. -/
def feasible (d k p q : Nat) : Prop :=
  p ≤ 2*d ∧ q ≤ 2*d ∧ p + q ≤ 2*d + 2*k ∧ 2*d ≤ p + q + 2*k

def canPass (a b R F d k : Nat) : Prop :=
  ∃ p q, feasible d k p q ∧ gate a b R F (p*q)

theorem sharp (a b R F d k : Nat) (hk : k ≤ d) :
    canPass a b R F d k ↔ gate a b R F ((d+k)*(d+k)) := by
  constructor
  · rintro ⟨p,q,h,ok⟩
    have bound := pair_cap p q (d+k) (by unfold feasible at h; omega)
    exact Nat.le_trans ok (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left bound b))
  · intro ok
    exact ⟨d+k, d+k, by unfold feasible; omega, ok⟩

/-- Binary teacher perfect on each history, reset predicts 1/2 on each.
The sharp threshold for output separation lies in (0.4142,0.4143] for
half the gain and (0.7411,0.7412] for four fifths. This is a constructed
task, not an estimated property of the validation text. -/
def binary (a b k : Nat) := canPass a b (10000*10000) (20000*20000) 10000 k
theorem binary_limits :
    ¬ binary 1 2 4142 ∧ binary 1 2 4143 ∧
    ¬ binary 4 5 7411 ∧ binary 4 5 7412 := by
  unfold binary
  rw [sharp _ _ _ _ _ _ (by decide), sharp _ _ _ _ _ _ (by decide),
      sharp _ _ _ _ _ _ (by decide), sharp _ _ _ _ _ _ (by decide)]
  unfold gate
  decide

/-- A list of balanced collisions. Each pair can have a different
ambiguous state and a different probability allocation. -/
def joint : List (Nat × Nat) → Nat
  | [] => 1
  | (p,q) :: rest => (p*q) * joint rest

theorem many_collisions (rows : List (Nat × Nat)) (d : Nat)
    (budget : ∀ x ∈ rows, x.1 + x.2 ≤ 2*d) :
    joint rows ≤ (d*d)^rows.length := by
  induction rows with
  | nil => simp [joint]
  | cons x xs ih =>
    obtain ⟨p,q⟩ := x
    have h : p+q ≤ 2*d := budget (p,q) (by simp)
    have t := ih (fun z hz => budget z (by simp [hz]))
    rw [joint, List.length_cons, Nat.pow_succ, Nat.mul_comm _ (d*d)]
    exact Nat.mul_le_mul (pair_cap p q d h) t

/-- A toy dataset has m perfectly readable single targets and n
ambiguous pairs. Reset is uniform; full is perfect. The best likelihood
ratio vs reset is 2^m. This remains true for arbitrary positive d.
A decoder can attain it by giving probability 1 to the readable labels
and 1/2 to both outcomes in each ambiguous pair. -/
def limit (m n d : Nat) := 2^m * d^(m + 2*n)

theorem mixed_cap (rows : List (Nat × Nat)) (m d readable : Nat)
    (budget : ∀ x ∈ rows, x.1+x.2 ≤ 2*d) (ok : readable ≤ (2*d)^m) :
    readable * joint rows ≤ limit m rows.length d := by
  have h := Nat.mul_le_mul ok (many_collisions rows d budget)
  unfold limit
  rw [Nat.pow_add, Nat.pow_mul, Nat.pow_two, ← Nat.mul_assoc, ← Nat.mul_pow]
  exact h

theorem attainable (m n d : Nat) :
    (2*d)^m * joint (List.replicate n (d,d)) = limit m n d := by
  have h : joint (List.replicate n (d,d)) = (d*d)^n := by
    induction n with
    | zero => simp [joint]
    | succ i ih => rw [List.replicate_succ, joint, ih, Nat.pow_succ, Nat.mul_comm]
  rw [h]
  unfold limit
  rw [Nat.pow_add, Nat.pow_mul, Nat.pow_two, ← Nat.mul_assoc, ← Nat.mul_pow]

/-- Tight feasibility criterion for the preceding toy population.
It uses the number of targets, not the number of unique summaries. -/
theorem recovery_iff (a b m n d : Nat) (hd : 0 < d) :
    gate a b (d^(m+2*n)) ((2*d)^(m+2*n)) (limit m n d) ↔
      a*(m+2*n) ≤ b*m := by
  unfold gate limit
  rw [Nat.mul_pow 2 d, Nat.mul_pow, Nat.mul_pow]
  simp only [Nat.mul_assoc]
  rw [Nat.mul_comm ((d^(m+2*n))^b) ((d^(m+2*n))^a)]
  rw [Nat.mul_le_mul_right_iff (Nat.mul_pos (Nat.pow_pos (Nat.pow_pos hd))
      (Nat.pow_pos (Nat.pow_pos hd))), ← Nat.pow_mul, ← Nat.pow_mul,
      Nat.pow_le_pow_iff_right (by decide : 1 < 2), Nat.mul_comm _ a, Nat.mul_comm _ b]

#print axioms separation
#print axioms pair_cap
#print axioms collision_ceiling
#print axioms sharp
#print axioms binary_limits
#print axioms many_collisions
#print axioms mixed_cap
#print axioms attainable
#print axioms recovery_iff
end PBF.Likelihood

/-!
# Exact arithmetic mean–geometric mean bound for 2^k observations

When masses are expressed in a common integer unit, the product of
assigned masses is bounded by the product at their shared mean budget.
The list length is positive and may be as small as one. No logarithms,
division, real-number rounding or positivity of individual masses is needed.
-/
namespace PBF.Uniform
set_option autoImplicit false
set_option maxHeartbeats 1000000

def massProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * massProd xs

theorem massProd_append (xs ys : List Nat) :
    massProd (xs ++ ys) = massProd xs * massProd ys := by
  induction xs with
  | nil => simp [massProd]
  | cons x xs ih => simp only [List.cons_append, massProd, ih, Nat.mul_assoc]

private theorem add_sum (xs ys : List Nat) :
    (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.cons_append, List.sum_cons, ih, Nat.add_assoc]

private theorem pair_bound (x y : Nat) : 4 * (x*y) ≤ (x+y)^2 := by
  rw [Nat.pow_two]
  rcases Nat.le_total x y with h | h
  · obtain ⟨z, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [Nat.add_mul, Nat.mul_add, Nat.mul_comm]
    omega
  · obtain ⟨z, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [Nat.add_mul, Nat.mul_add, Nat.mul_comm]
    omega

private theorem double_bound (n a b p q : Nat)
    (hp : n^n * p ≤ a^n) (hq : n^n * q ≤ b^n) :
    (n*2)^(n*2) * (p*q) ≤ (a+b)^(n*2) := by
  calc
    (n*2)^(n*2) * (p*q) = 4^n * ((n^n * p)*(n^n * q)) := by
      rw [Nat.mul_comm n 2, Nat.pow_mul, Nat.mul_pow 2 n 2,
          show (2:Nat)^2 = 4 from rfl, Nat.pow_two, Nat.mul_pow, Nat.mul_pow]
      simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
    _ ≤ 4^n * (a^n * b^n) := Nat.mul_le_mul_left _ (Nat.mul_le_mul hp hq)
    _ = (4 * (a*b))^n := by rw [Nat.mul_pow, Nat.mul_pow]
    _ ≤ ((a+b)^2)^n := Nat.pow_le_pow_left (pair_bound a b) n
    _ = (a+b)^(n*2) := by rw [← Nat.pow_mul, Nat.mul_comm 2 n]

/-- Division-free AM–GM. Each induction step compares two equal halves. -/
theorem scaled_geometric (xs : List Nat) (k : Nat) (len : xs.length = 2^k) :
    xs.length^xs.length * massProd xs ≤ xs.sum^xs.length := by
  induction k generalizing xs with
  | zero =>
    rw [Nat.pow_zero] at len
    obtain ⟨x,rfl⟩ := List.length_eq_one_iff.mp len
    simp [massProd]
  | succ k ih =>
    rw [Nat.pow_succ] at len
    let n := 2^k
    let l := xs.take n
    let r := xs.drop n
    have hl : l.length = n := by
      rw [List.length_take, Nat.min_eq_left]
      change 2^k ≤ xs.length
      omega
    have hr : r.length = n := by
      rw [List.length_drop]
      change xs.length - 2^k = 2^k
      omega
    have left := ih l hl
    have right := ih r hr
    rw [hl] at left
    rw [hr] at right
    have both : l ++ r = xs := List.take_append_drop _ _
    rw [len, ← both, massProd_append, add_sum]
    exact double_bound n _ _ _ _ left right

theorem geometric (xs : List Nat) (k m : Nat) (len : xs.length = 2^k)
    (budget : xs.sum ≤ xs.length * m) : massProd xs ≤ m^xs.length := by
  have pos : 0 < xs.length := by rw [len]; exact Nat.pow_pos (by decide)
  have h := Nat.le_trans (scaled_geometric xs k len) (Nat.pow_le_pow_left budget xs.length)
  rw [Nat.mul_pow] at h
  exact Nat.le_of_mul_le_mul_left h (Nat.pow_pos pos)

#print axioms massProd_append
#print axioms scaled_geometric
#print axioms geometric
end PBF.Uniform

/-!
# Average recovery for a specified uniform recall task

Let H be all 2^s equally likely remote histories and C the codebook.
For a fixed code, the decoder predicts all remote IDs, one query per index.
For instance, multiplying the per-query distributions (same code, separate
queries) gives a normalized joint distribution on H. An autoregressive
distribution over the requested answer sequence works as well. We assume
that normalization explicitly, allowing a subdistribution. No earlier
history is available through other inputs. A fixed replay suffix is fine.

Scale the joint probabilities by D = 2^s * base. Uniform reset has mass
base on every true history. A perfect full-history reader has mass D.
Under those assumptions, even with an arbitrary encoder and decoder,
the fraction of average log loss recoverable cannot exceed code bits /
source bits. This is a statement about an explicit task distribution.
Natural text is not assumed to be uniformly random, and a frozen full
model need not be a perfect reader. Do not substitute these numbers for
a measurement on the model.
-/
namespace PBF.Uniform
set_option autoImplicit false
variable {H C : Type}

private theorem sum_le (xs : List H) (f g : H → Nat)
    (h : ∀ i ∈ xs, f i ≤ g i) :
    (xs.map f).sum ≤ (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h x (by simp)) (ih fun i hi => h i (by simp [hi]))

private theorem cell_le (xs : List C) (f : C → Nat)
    (c : C) (hc : c ∈ xs) : f c ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp at hc
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hc with e | m
    · subst x; omega
    · have := ih m
      omega

private theorem sum_add (xs : List H) (f g : H → Nat) :
    (xs.map (fun i => f i + g i)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons] at *
    omega

/-- Sum over all codes and histories. Each code has at most D units. -/
private theorem book_bound (hs : List H) (cs : List C) (w : C → H → Nat)
    (D : Nat) (normal : ∀ c ∈ cs, (hs.map (w c)).sum ≤ D) :
    (hs.map (fun h => (cs.map (fun c => w c h)).sum)).sum ≤ cs.length * D := by
  induction cs with
  | nil =>
    induction hs with
    | nil => simp
    | cons x xs ih => simpa using ih (fun c hc => by simp at hc)
  | cons x xs ih =>
    have one := normal x (by simp)
    have rest := ih (fun c hc => normal c (by simp [hc]))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    rw [sum_add]
    omega

theorem mass_budget (hs : List H) (cs : List C) (encode : H → C)
    (w : C → H → Nat) (D : Nat)
    (range : ∀ h ∈ hs, encode h ∈ cs)
    (normal : ∀ c ∈ cs, (hs.map (w c)).sum ≤ D) :
    (hs.map (fun h => w (encode h) h)).sum ≤ cs.length * D := by
  apply Nat.le_trans _ (book_bound hs cs w D normal)
  apply sum_le
  intro h hh
  exact cell_le cs (fun c => w c h) (encode h) (range h hh)

/-- w c h is the scaled joint likelihood assigned to answer h, given c.
All comparisons are exact rational likelihood comparisons. -/
theorem likelihood_cap (hs : List H) (cs : List C) (encode : H → C)
    (w : C → H → Nat) (s k base : Nat)
    (population : hs.length = 2^s) (budget : cs.length ≤ 2^k)
    (range : ∀ h ∈ hs, encode h ∈ cs)
    (normal : ∀ c ∈ cs, (hs.map (w c)).sum ≤ (2^s)*base) :
    massProd (hs.map (fun h => w (encode h) h)) ≤ (2^k * base)^hs.length := by
  have h := mass_budget hs cs encode w _ range normal
  have h' := Nat.le_trans h (Nat.mul_le_mul_right _ budget)
  rw [Nat.mul_left_comm (2^k) (2^s) base, ← population] at h'
  have z := geometric (hs.map (fun h => w (encode h) h)) s (2^k*base)
    (by rw [List.length_map, population]) (by rw [List.length_map]; exact h')
  rw [List.length_map] at z
  exact z

/-- Cancel the common denominators and the number of histories. -/
theorem log_fraction (s k base n a b : Nat) (pos : 0 < base) (nonempty : 0 < n) :
    PBF.Likelihood.gate a b (base ^ n) ((2^s*base)^n) ((2^k*base)^n) ↔
      a*s ≤ b*k := by
  unfold PBF.Likelihood.gate
  rw [Nat.mul_pow (2^s) base, Nat.mul_pow (2^k) base, Nat.mul_pow, Nat.mul_pow]
  simp only [Nat.mul_assoc]
  rw [Nat.mul_comm ((base^n)^b) ((base^n)^a)]
  rw [Nat.mul_le_mul_right_iff (Nat.mul_pos (Nat.pow_pos (Nat.pow_pos pos))
      (Nat.pow_pos (Nat.pow_pos pos))), ← Nat.pow_mul, ← Nat.pow_mul,
      ← Nat.pow_mul, ← Nat.pow_mul, Nat.pow_le_pow_iff_right (by decide : 1 < 2)]
  rw [Nat.mul_left_comm s n a, Nat.mul_left_comm k n b,
    Nat.mul_le_mul_left_iff nonempty, Nat.mul_comm s a, Nat.mul_comm k b]

theorem necessary_bits (hs : List H) (cs : List C) (encode : H → C)
    (w : C → H → Nat) (s k base a b : Nat) (pos : 0 < base)
    (population : hs.length = 2^s) (budget : cs.length ≤ 2^k)
    (range : ∀ h ∈ hs, encode h ∈ cs)
    (normal : ∀ c ∈ cs, (hs.map (w c)).sum ≤ (2^s)*base)
    (passes : PBF.Likelihood.gate a b (base^hs.length) ((2^s*base)^hs.length)
        (massProd (hs.map (fun h => w (encode h) h)))) :
    a*s ≤ b*k := by
  have le := likelihood_cap hs cs encode w s k base population budget range normal
  have ne : 0 < hs.length := by rw [population]; exact Nat.pow_pos (by decide)
  apply (log_fraction s k base hs.length a b pos ne).mp
  exact Nat.le_trans passes (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left le b))

/-- Apply the necessary condition to 119 independent uniform IDs. FP32
and FP16 are credited with every raw bit. The checks are strict upper
bounds of 57.4% and 28.7% at rank 32. They give necessary widths for
80% or 50% on this distribution. No sufficiency claim for a real head. -/
theorem uniform119 (r : Nat) :
    1000*(32*32) < 574*(15*119) ∧ 1000*(16*32) < 287*(15*119) ∧
    (4*(15*119) ≤ 5*(32*r) ↔ 45 ≤ r) ∧
    (4*(15*119) ≤ 5*(16*r) ↔ 90 ≤ r) ∧
    (15*119 ≤ 2*(32*r) ↔ 28 ≤ r) ∧
    (15*119 ≤ 2*(16*r) ↔ 56 ≤ r) := by omega

#print axioms mass_budget
#print axioms likelihood_cap
#print axioms log_fraction
#print axioms necessary_bits
#print axioms uniform119
end PBF.Uniform

/-!
# What follows from the printed numbers, conditional on the estimates

These tests cannot verify cached coefficients, re-run the model or validate
a bootstrap. They certify implications of input bounds and rounding. The
numeric values are from the PDF tables in experiments 07 (fixed plus
exploratory replay), 08 (matched nested readout), and 09 (rank sweep).
-/
namespace PBF.Evidence
set_option autoImplicit false

/-- Recovery lower endpoints measured in thousandths of a percentage
point. The old replay comparison was exploratory. -/
def passLower (whole late : Int) : Prop := 80000 ≤ whole ∧ 50000 ≤ late

theorem printed_gates :
    ¬ passLower 68270 25420 ∧
    ¬ passLower 84530 39220 ∧
    ¬ passLower 83766 48275 ∧
    ¬ passLower 81010 41970 ∧
    ¬ passLower 77420 25800 := by
  unfold passLower
  decide

/-- Perturb every late-window table value by up to a full unit in the
last printed decimal, represented here in billionths of a nat. The rank
ordering still holds. The static comparator clears the 50% point gate,
but no confidence interval for that comparator can be inferred here. -/
def close (actual printed : Int) := printed - 1000 ≤ actual ∧ actual ≤ printed + 1000

theorem late09 (reset full replay staticHead r32 r64 r128 r512 : Int)
    (a : close reset 6153995000) (b : close full 6095842000)
    (c : close replay 6136043000) (d : close staticHead 6121108000)
    (e : close r32 6125770000) (f : close r64 6130592000)
    (g : close r128 6133051000) (h : close r512 6135126000) :
    full < staticHead ∧ staticHead < r32 ∧ r32 < r64 ∧ r64 < r128 ∧
    r128 < r512 ∧ r512 < replay ∧ replay < reset ∧
    2*(reset-staticHead) > reset-full ∧
    2*(reset-r32) < reset-full ∧
    9354000 ≤ r512-r32 ∧ r512-r32 ≤ 9358000 ∧
    100*(replay-r512) < 9*(replay-r32) := by
  unfold close at *
  omega

theorem whole09 (reset full staticHead : Int)
    (a : close reset 6355177000) (b : close full 6052074000)
    (c : close staticHead 6095762000) :
    full < staticHead ∧ staticHead < reset ∧ 5*(reset-staticHead) > 4*(reset-full) := by
  unfold close at *
  omega

/-- A zero-correction option guarantees no worse score on the criterion
actually minimized. The score may be a validation NLL. This guarantees
nothing for a different loss or fresh documents. -/
theorem zero_fallback {H : Type} (loss : H → Int) (zero chosen : H)
    (allowed : H → Prop) (ok : allowed zero)
    (best : ∀ h, allowed h → loss chosen ≤ loss h) :
    loss chosen ≤ loss zero := best zero ok

/-- Even an exact validation minimizer with a zero option may lose on test. -/
theorem fresh_failure :
    ∃ validation test : Bool → Nat,
      (∀ h, validation true ≤ validation h) ∧
      validation true < validation false ∧ test false < test true := by
  refine ⟨fun h => if h then 0 else 1, fun h => if h then 1 else 0, ?_, ?_, ?_⟩
  · intro h
    cases h <;> decide
  · decide
  · decide

#print axioms printed_gates
#print axioms late09
#print axioms whole09
#print axioms zero_fallback
#print axioms fresh_failure
end PBF.Evidence

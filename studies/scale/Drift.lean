import Std

/-!
# A frozen direction probe for two embedding displacements

Each coordinate records three checkpoint values, in order. The feature
is the sign of the dot product of consecutive displacements. This is
the sign of their cosine for nonzero displacements. At zero it abstains.
The correction amplitude is fixed before evaluating the forecast.
A residual is observed change (e.g. JS divergence) minus the control's
forecast. Use one common fixed-point unit for residuals and amplitude.

The decision compares the same rows, so the MSE denominators cancel.
This concerns prediction error only. It does not imply faster training.
-/
namespace Drift
set_option autoImplicit false

structure Row where
  trajectory : List (Int × Int × Int)
  residual : Int

def dot (r : Row) : Int :=
  (r.trajectory.map (fun (x,y,z) => (y-x)*(z-y))).sum

def adjustment (a : Int) (r : Row) : Int :=
  if 0 < dot r then a else if dot r < 0 then -a else 0

/-- Discard the earliest checkpoint, retaining the entire last displacement. -/
def lastTwo (r : Row) := r.trajectory.map (fun xyz => xyz.2)

/-- Two snapshots cannot identify the two-step sign for arbitrary histories.
Even knowing that both step lengths equal one does not distinguish the
witnesses. Three snapshots suffice by direct evaluation of adjustment. -/
theorem two_snapshots_insufficient (f : List (Int × Int) → Int) :
    ¬ (∀ r : Row, f (lastTwo r) = adjustment 1 r) := by
  intro h
  have a := h ⟨[(2,1,0)],0⟩
  have b := h ⟨[(0,1,0)],0⟩
  change f [(1,0)] = 1 at a
  change f [(1,0)] = -1 at b
  omega

def sq (x : Int) : Int := x*x

def total (f : Row → Int) (rs : List Row) : Int :=
  (rs.map f).sum

def base (rs : List Row) := total (fun r => sq r.residual) rs
def afterProbe (a : Int) (rs : List Row) :=
  total (fun r => sq (r.residual - adjustment a r)) rs
def alignment (a : Int) (rs : List Row) :=
  total (fun r => r.residual * adjustment a r) rs
def energy (a : Int) (rs : List Row) :=
  total (fun r => sq (adjustment a r)) rs

def passes (a : Int) (rs : List Row) : Prop :=
  0 < base rs ∧ 20 * afterProbe a rs ≤ 19 * base rs

theorem decomposition (a : Int) (rs : List Row) :
    afterProbe a rs = base rs - 2*alignment a rs + energy a rs := by
  have expand (x y : Int) : sq (x-y) = sq x - 2*(x*y) + sq y := by
    unfold sq
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm y x]
    omega
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    simp only [afterProbe, base, alignment, energy, total, List.map_cons,
      List.sum_cons] at *
    rw [expand, ih]
    omega

/-- Exact test on arbitrary held-out rows for the actual frozen correction.
No slope is chosen using held-out labels. -/
theorem frozen_five_percent (a : Int) (rs : List Row) :
    passes a rs ↔ 0 < base rs ∧
    base rs + 20 * energy a rs ≤ 40 * alignment a rs := by
  unfold passes
  rw [decomposition]
  omega

private theorem total_append (f : Row → Int) (rs ss : List Row) :
    total f (rs ++ ss) = total f rs + total f ss := by
  induction rs with
  | nil => simp [total]
  | cons r rs ih =>
    simp only [total, List.cons_append, List.map_cons, List.sum_cons] at *
    rw [ih, Int.add_assoc]

def copies : Nat → List Row → List Row
  | 0, _ => []
  | n+1, rs => rs ++ copies n rs

theorem copies_total (n : Nat) (rs : List Row) (f : Row → Int) :
    total f (copies n rs) = (n : Int) * total f rs := by
  induction n with
  | zero => simp [copies, total]
  | succ n ih =>
    rw [copies, total_append, ih, Int.natCast_succ, Int.add_mul, Int.one_mul,
      Int.add_comm]

/-- Duplicating an arbitrary fixed test distribution cannot change the verdict.
Fresh samples may change the distribution or improve uncertainty estimates. -/
theorem replication (n : Nat) (hn : 0 < n) (rs : List Row) (a : Int) :
    passes a (copies n rs) ↔ passes a rs := by
  unfold passes base afterProbe
  rw [copies_total, copies_total, Int.mul_left_comm 20 (n : Int),
      Int.mul_left_comm 19 (n : Int)]
  have hp : (0 : Int) < n := by omega
  constructor
  · rintro ⟨h, g⟩
    refine ⟨?_, Int.le_of_mul_le_mul_left g hp⟩
    apply Classical.byContradiction
    intro hneg
    have hle := Int.mul_le_mul_of_nonneg_left (Int.not_lt.mp hneg) (Int.le_of_lt hp)
    rw [Int.mul_zero] at hle
    omega
  · rintro ⟨h, g⟩
    exact ⟨Int.mul_pos hp h, Int.mul_le_mul_of_nonneg_left g (Int.le_of_lt hp)⟩

/-!
A balanced family. Both signs of residual appear equally often, all
displacements have unit length, and every trajectory ends at zero.
Residuals ±4 are consistent, for example, with outcomes 0.14 and 0.06
about a 0.10 forecast, measured in units of 0.01. The probe changes
the forecast by ±0.01. These are constructed values, not measured JS.
-/

def agree : List Row :=
  [⟨[(-2,-1,0)],4⟩, ⟨[(0,1,0)],-4⟩]
def oppose : List Row :=
  [⟨[(-2,-1,0)],-4⟩, ⟨[(0,1,0)],4⟩]
def neutral : List Row :=
  [⟨[(-1,0,0),(-1,-1,0)],4⟩, ⟨[(-1,0,0),(-1,-1,0)],-4⟩]

def sample (p q z : Nat) :=
  copies p agree ++ copies q oppose ++ copies z neutral

theorem balanced_errors (p q z : Nat) :
    base (sample p q z) = 32*((p : Int)+q+z) ∧
    afterProbe 1 (sample p q z) = 18*(p : Int)+50*q+32*z := by
  unfold base afterProbe sample
  simp only [total_append, copies_total]
  change (p : Int)*32 + q*32 + z*32 = _ ∧
    (p : Int)*18 + q*50 + z*32 = _
  omega

/-- p pairs predicted correctly, q incorrectly, z abstentions.
At full coverage, 49 out of 80 correct (61.25%) is exactly the 5% gate
for these residual and amplitude magnitudes only. -/
theorem balanced_five_percent (p q z : Nat) :
    passes 1 (sample p q z) ↔ 0 < p+q+z ∧ 49*q + 4*z ≤ 31*p := by
  unfold passes
  rw [(balanced_errors p q z).1, (balanced_errors p q z).2]
  omega

theorem boundary :
    passes 1 (sample 49 31 0) ∧ ¬passes 1 (sample 48 32 0) := by
  rw [balanced_five_percent, balanced_five_percent]
  decide

/-- Every positive number of balanced pairs permits both outcomes,
even with the same marginal residuals and same trajectories. -/
theorem no_sample_count_threshold (n : Nat) (hn : 0 < n) :
    passes 1 (sample n 0 0) ∧ ¬passes 1 (sample 0 n 0) := by
  rw [balanced_five_percent, balanced_five_percent]
  omega

/-- Inputs from the corrected magnitude-only follow-up in basis points.
This checks the reported point estimates, with no inference about an
untested directional feature, statistical significance or model size. -/
theorem magnitude_only_report :
    (2 : Nat) < 500 ∧ 4 < 500 ∧ 250*2 = 500 ∧ 125*4 = 500 := by decide

/-- Global whitening sees only the Gram entries. Every downstream procedure
fed these same entries is invariant to a common permutation of the rows. -/
def gram {I : Type} (ds : List (I → Int)) (i j : I) :=
  (ds.map fun v => v i * v j).sum
theorem shuffle_invariant {I : Type} {ds es : List (I → Int)}
    (shuffle : ds.Perm es) : gram ds = gram es := by
  funext i j
  induction shuffle with
  | nil => rfl
  | cons _ _ ih =>
    simp only [gram,List.map_cons,List.sum_cons] at *
    rw [ih]
  | swap =>
    simp only [gram,List.map_cons,List.sum_cons]
    omega
  | trans _ _ u v => exact Eq.trans u v

/-- Screen values in units of 0.00001 BPB. Positive gain is good.
Full mixture, drift vs counts, minus the required lead of 0.005. -/
theorem normalized_result :
    (197182 : Int) - 197740 - 500 = -1058 ∧
    (197766 : Int) - 197740 = 26 ∧
    (197766 : Int) - 197733 = 33 := by decide

end Drift

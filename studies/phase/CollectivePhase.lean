import Std

/-!
# Coupled squared-ReLU channels, finite model

This model is not an implementation of transformer training. A channel
has two tied input factors x and one output factor z, approximately
following the projected gradient of a cubic with cooperative feedback.
Its observable contribution is x²z. Sixteen equal-weight channels split
into untreated and reparameterized cohorts. Units are 1/10000 and
integer division always floors. The ceiling 2 is a modeling choice.
Empty cohorts are represented by a zero pair, which remains zero.

All claims below are about this exact recurrence. No statistical
assumption or transfer to a language model is built into the proofs.
-/

namespace Collective
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 4096

def Q := 10000
def population := 16
def beta := 7000

structure Channel where
  x : Nat
  z : Nat
  deriving DecidableEq, Repr

structure State where
  untreated : Channel
  treated : Channel
  deriving DecidableEq, Repr

def zero : Channel := ⟨0,0⟩
def top : Channel := ⟨2*Q,2*Q⟩
def low : State := ⟨zero,zero⟩

def initialA (a : Nat) : Channel := ⟨91*a,289*a⟩
def initialB (a : Nat) : Channel := ⟨221*a,49*a⟩

def output (w : Channel) := w.x*w.x*w.z
def normSq (w : Channel) := 2*w.x*w.x + w.z*w.z

/-- A rational rescaling of the channel leaves both the cubic output
and the squared length in the three-factor metric unchanged. -/
theorem same_function_and_norm (a : Nat) :
    output (initialA a) = output (initialB a) ∧
    normSq (initialA a) = normSq (initialB a) := by
  simp only [output, normSq, initialA, initialB, Nat.mul_assoc]
  simp only [Nat.mul_left_comm a 91, Nat.mul_left_comm a 289,
    Nat.mul_left_comm a 221, Nat.mul_left_comm a 49]
  omega

def pair (k : Nat) (a b : Channel) : State :=
  ⟨if k = population then zero else a, if k = 0 then zero else b⟩

def init (k : Nat) := pair k (initialA 65) (initialB 65)
def high (k : Nat) := pair k top top

def total (k : Nat) (s : State) (f : Channel → Nat) :=
  (population-k)*f s.untreated + k*f s.treated

def mean (k : Nat) (s : State) := total k s output / (population*Q*Q)
def gain (g k : Nat) (s : State) := g + mean k s * beta / Q

def move (g : Nat) (w : Channel) : Channel :=
  ⟨min (2*Q) ((w.x*Q*Q + g*w.x*w.z)/(2*Q*Q)),
   min (2*Q) ((w.z*Q*Q + g*w.x*w.x)/(2*Q*Q))⟩

def step (g k : Nat) (s : State) : State :=
  let field := gain g k s
  ⟨move field s.untreated, move field s.treated⟩

def run (g k : Nat) : Nat → State
  | 0 => init k
  | t+1 => step g k (run g k t)

/-- A Boolean bounded-universal check with an explicit elimination rule. -/
def every (n : Nat) (f : Nat → Bool) := (List.range n).all f

theorem extract {n i : Nat} {f : Nat → Bool} (h : every n f = true)
    (hi : i < n) : f i = true :=
  List.all_eq_true.mp h i (List.mem_range.mpr hi)

theorem initial_matching (k : Nat) (hk : k ≤ 16) :
    total k (init k) output = total 0 (init 0) output ∧
    total k (init k) normSq = total 0 (init 0) normSq ∧
    mean k (init k) = mean 0 (init 0) := by
  have h : every 17 (fun i => decide (
      total i (init i) output = total 0 (init 0) output ∧
      total i (init i) normSq = total 0 (init 0) normSq ∧
      mean i (init i) = mean 0 (init 0))) = true := by decide
  exact of_decide_eq_true (extract h (show k < 17 by omega))

/-- A fixed point reached by t stays fixed for all later natural times. -/
theorem stays {g k t : Nat} {s : State}
    (arrive : run g k t = s) (locked : step g k s = s)
    {u : Nat} (hu : t ≤ u) : run g k u = s := by
  obtain ⟨n,rfl⟩ := Nat.exists_eq_add_of_le hu
  clear hu
  induction n with
  | zero => exact arrive
  | succ n ih => rw [Nat.add_succ, run, ih, locked]

/-- Full finite sweep, including the two cases of an empty cohort. -/
theorem sweep : every 17 (fun k => decide (
    (k ≤ 3 → run 4900 k 24 = low) ∧
    (4 ≤ k → run 4900 k 9 = high k) ∧
    step 4900 k (high k) = high k ∧ high k ≠ low)) = true := by
  decide +kernel

theorem low_locked (g k : Nat) : step g k low = low := by
  simp [step, move, low,zero]

theorem below_threshold (k t : Nat) (hk : k ≤ 3) (ht : 24 ≤ t) :
    run 4900 k t = low := by
  have h := of_decide_eq_true (extract sweep (show k < 17 by omega))
  exact stays (h.1 hk) (low_locked 4900 k) ht

theorem at_or_above (k t : Nat) (hmin : 4 ≤ k) (hmax : k ≤ 16)
    (ht : 9 ≤ t) : run 4900 k t = high k := by
  have h := of_decide_eq_true (extract sweep (show k < 17 by omega))
  exact stays (h.2.1 hmin) h.2.2.1 ht

/-- A single sharp criterion for the entire population after settling. -/
theorem critical_mass (k t : Nat) (hk : k ≤ 16) (ht : 24 ≤ t) :
    run 4900 k t = high k ↔ 4 ≤ k := by
  constructor
  · intro reached
    apply Classical.byContradiction
    intro small
    have h := of_decide_eq_true (extract sweep (show k < 17 by omega))
    exact h.2.2.2 (reached.symm.trans (below_threshold k t (by omega) ht))
  · intro enough
    exact at_or_above k t enough hk (by omega)

/-- A single cohort need not saturate before starting to drive the other.
By step seven the four seeds have saturated. The other twelve have not.
At step nine all sixteen are at the cap. -/
theorem recruitment :
    run 4900 4 7 = ⟨⟨9765,9765⟩,top⟩ ∧
    run 4900 4 8 = ⟨⟨16224,16224⟩,top⟩ ∧
    run 4900 4 9 = high 4 ∧
    run 4900 3 7 = ⟨⟨4367,4367⟩,⟨10943,10943⟩⟩ := by decide +kernel

/-- If every channel sees the same precomputed sequence of gains,
reparameterizing other channels cannot change an untouched trajectory.
This includes zero coupling and a replay of a reference gain sequence. -/
def forced (gainAt : Nat → Nat) (k : Nat) : Nat → State
  | 0 => init k
  | t+1 =>
    let s := forced gainAt k t
    ⟨move (gainAt t) s.untreated, move (gainAt t) s.treated⟩

theorem no_recruitment_with_fixed_gain (gainAt : Nat → Nat) (k t : Nat)
    (hk : k < 16) :
    (forced gainAt k t).untreated = (forced gainAt 0 t).untreated := by
  induction t with
  | zero =>
    have hn : k ≠ 16 := by omega
    simp [forced, init, pair, population, hn]
  | succ t ih => simp only [forced,ih]

/-- First arrival is defined by equality at a specific step and exclusion
of every earlier step, without relying on monotonicity of trajectories. -/
def FirstHit (g k t : Nat) : Prop :=
  run g k t = high k ∧ ∀ j, j < t → run g k j ≠ high k

def hitCheck (g k t : Nat) : Bool :=
  decide (run g k t = high k) &&
  every t (fun j => decide (run g k j ≠ high k))

theorem hit_sound {g k t : Nat} (checked : hitCheck g k t = true) :
    FirstHit g k t := by
  have h := Bool.and_eq_true_iff.mp checked
  exact ⟨of_decide_eq_true h.1, fun j hj => of_decide_eq_true (extract h.2 hj)⟩

theorem first_four : FirstHit 4900 4 9 :=
  hit_sound (by decide +kernel)

theorem baseline_and_intervention :
    FirstHit 5230 0 10 ∧ FirstHit 5230 4 5 :=
  ⟨hit_sound (by decide +kernel), hit_sound (by decide +kernel)⟩

theorem strong_drive_tie :
    FirstHit 6000 0 4 ∧ FirstHit 6000 4 4 :=
  ⟨hit_sound (by decide +kernel), hit_sound (by decide +kernel)⟩

/-- Setup includes all intervention-only work. Cost units may be any
common ticks, with equal per-step costs assumed in this comparison. -/
def cost (updates tick setup : Nat) := updates * tick + setup

theorem repays_iff (base variant tick setup : Nat) :
    cost variant tick setup < cost base tick 0 ↔
    setup < (base - variant)*tick := by
  unfold cost
  rw [Nat.sub_mul]
  omega

theorem net_model_saving (tick : Nat) (ht : 0 < tick) :
    FirstHit 5230 0 10 ∧ FirstHit 5230 4 5 ∧
    cost 5 tick tick < cost 10 tick 0 ∧
    5 * cost 5 tick tick = 3 * cost 10 tick 0 ∧
    10 * cost 5 tick tick ≤ 9 * cost 10 tick 0 := by
  obtain ⟨u,v⟩ := baseline_and_intervention
  refine ⟨u,v,?_⟩
  unfold cost
  omega

theorem break_even (tick setup : Nat) :
    (cost 5 tick setup < cost 10 tick 0 ↔ setup < 5*tick) ∧
    (5*tick ≤ setup → cost 10 tick 0 ≤ cost 5 tick setup) := by
  unfold cost
  omega

theorem no_unconditional_gain (tick setup : Nat) :
    FirstHit 6000 0 4 ∧ FirstHit 6000 4 4 ∧
    cost 4 tick 0 ≤ cost 4 tick setup := by
  obtain ⟨u,v⟩ := strong_drive_tie
  refine ⟨u,v,?_⟩
  unfold cost
  omega

#print axioms same_function_and_norm
#print axioms initial_matching
#print axioms stays
#print axioms sweep
#print axioms low_locked
#print axioms below_threshold
#print axioms at_or_above
#print axioms critical_mass
#print axioms recruitment
#print axioms no_recruitment_with_fixed_gain
#print axioms hit_sound
#print axioms first_four
#print axioms baseline_and_intervention
#print axioms strong_drive_tie
#print axioms repays_iff
#print axioms net_model_saving
#print axioms break_even
#print axioms no_unconditional_gain
/-- Every integer field in this grid interval keeps the split between
three and four treated channels. This is a finite robustness check. -/
theorem threshold_band (g t : Nat) (lo : 4890 ≤ g) (hi : g ≤ 4900)
    (ht : 24 ≤ t) : run g 3 t = low ∧ run g 4 t = high 4 := by
  have grid : every 11 (fun i => decide (
      run (4890+i) 3 24 = low ∧ run (4890+i) 4 9 = high 4 ∧
      step (4890+i) 4 (high 4) = high 4)) = true := by decide +kernel
  have h := of_decide_eq_true (extract grid (show g-4890 < 11 by omega))
  have he : 4890 + (g-4890) = g := by omega
  rw [he] at h
  exact ⟨stays h.1 (low_locked g 3) ht, stays h.2.1 h.2.2 (by omega)⟩

/-- A second interval has finite hitting times for both policies.
Every one of these 41 field settings saves at least 25% at one extra
update of overhead. These settings were chosen by exploring the model. -/
theorem saving_band (g tick : Nat) (lo : 5230 ≤ g) (hi : g ≤ 5270)
    (positive : 0 < tick) :
    ∃ t, 8 ≤ t ∧ t ≤ 10 ∧ FirstHit g 0 t ∧ FirstHit g 4 5 ∧
    cost 5 tick tick < cost t tick 0 ∧ 4*cost 5 tick tick ≤ 3*cost t tick 0 := by
  let count (i : Nat) := if i < 4 then 10 else if i < 16 then 9 else 8
  have grid : every 41 (fun i =>
      hitCheck (5230+i) 0 (count i) && hitCheck (5230+i) 4 5) = true := by
    decide +kernel
  have h := Bool.and_eq_true_iff.mp (extract grid (show g-5230 < 41 by omega))
  have he : 5230 + (g-5230) = g := by omega
  rw [he] at h
  have ht : 8 ≤ count (g-5230) ∧ count (g-5230) ≤ 10 := by
    unfold count
    split <;> first | omega | split <;> omega
  refine ⟨count (g-5230), ht.1, ht.2, hit_sound h.1, hit_sound h.2, ?_⟩
  have := Nat.mul_le_mul_right tick ht.1
  unfold cost
  omega

#print axioms threshold_band
#print axioms saving_band
/-- Control with self-feedback. Each channel sees its own contribution
in place of the population mean. The gain is no longer shared. -/
def selfGain (g : Nat) (w : Channel) := g + output w / (Q*Q) * beta / Q

def independent (g k : Nat) : Nat → State
  | 0 => init k
  | t+1 =>
    let s := independent g k t
    ⟨move (selfGain g s.untreated) s.untreated, move (selfGain g s.treated) s.treated⟩

theorem endpoint_gains (g : Nat) (s : State) :
    gain g 0 s = selfGain g s.untreated ∧ gain g 16 s = selfGain g s.treated := by
  have h (n : Nat) : 16*n / (16*Q*Q) = n / (Q*Q) := by
    rw [Nat.mul_assoc 16 Q Q]
    exact Nat.mul_div_mul_left n (Q*Q) (by decide)
  simp [gain, mean, total, selfGain, population, h]

/-- For nonempty cohorts the isolated evolution is exactly the
combination of the two homogeneous population runs. -/
theorem isolated_endpoints (g k t : Nat) (hl : 0 < k) (hu : k < 16) :
    independent g k t = ⟨(run g 0 t).untreated, (run g 16 t).treated⟩ := by
  induction t with
  | zero =>
    have h : k ≠ 0 := by omega
    have h' : k ≠ 16 := by omega
    simp [independent, run, init, pair, population, h, h']
  | succ t ih =>
    simp only [independent, run, step, ih, (endpoint_gains g (run g 0 t)).1,
      (endpoint_gains g (run g 16 t)).2]

theorem self_feedback_control :
    FirstHit 4900 16 4 ∧
    (∀ t, 4 ≤ t → (independent 4900 4 t).treated = top) ∧
    (∀ t, 24 ≤ t → independent 4900 4 t = ⟨zero,top⟩ ∧
      run 4900 4 t = ⟨top,top⟩) := by
  have first : FirstHit 4900 16 4 := hit_sound (by decide +kernel)
  have staysTop {t : Nat} (h : 4 ≤ t) : run 4900 16 t = high 16 :=
    stays first.1 (by decide +kernel) h
  refine ⟨first, ?_, ?_⟩
  · intro t ht
    rw [isolated_endpoints 4900 4 t (by decide) (by decide), staysTop ht]
    rfl
  · intro t ht
    rw [isolated_endpoints 4900 4 t (by decide) (by decide),
        below_threshold 0 t (by decide) ht, staysTop (by omega),
        at_or_above 4 t (by decide) (by decide) (by omega)]
    exact ⟨rfl,rfl⟩

#print axioms endpoint_gains
#print axioms isolated_endpoints
#print axioms self_feedback_control
end Collective

namespace Collective
/-!
The state target is not needed to get a separation. Test the value of the
actual model potential as well. For unscaled channels define

 M = mean(x²z)
 E = mean(x² + z²/2) - g M - beta M²/2.

The comparison E ≤ -1 uses the exact state coordinates without rounding
M. Multiplication by 2 * population² * Q⁷ clears every denominator.
-/
def energyTest (g k : Nat) (s : State) : Bool :=
  let p := total k s output
  let a := total k s normSq
  decide (a*population*Q^5 + 2*population^2*Q^7 ≤
          2*g*p*population*Q^3 + beta*p*p)

def firstEnergy (g k t : Nat) : Prop :=
  energyTest g k (run g k t) = true ∧
  ∀ j, j < t → energyTest g k (run g k j) = false

theorem energy_time :
    firstEnergy 5230 0 9 ∧ firstEnergy 5230 4 4 ∧ firstEnergy 4900 4 7 := by
  have aux (g k t : Nat)
      (h₁ : energyTest g k (run g k t) = true)
      (h₂ : every t (fun j => !(energyTest g k (run g k j))) = true) :
      firstEnergy g k t :=
    ⟨h₁, fun _ hj => by simpa using (extract h₂ hj)⟩
  exact ⟨aux _ _ _ (by decide +kernel) (by decide +kernel),
         aux _ _ _ (by decide +kernel) (by decide +kernel),
         aux _ _ _ (by decide +kernel) (by decide +kernel)⟩

/-- Place the same four changes in four separate groups of sixteen.
Spreading yields four low groups. Concentrating produces one high group. -/
theorem clustered_vs_spread (t : Nat) (ht : 24 ≤ t) :
    4 + 0 + 0 + 0 = (1+1+1+1 : Nat) ∧
    run 4900 1 t = low ∧ run 4900 0 t = low ∧
    run 4900 4 t = high 4 ∧ high 4 ≠ low := by
  exact ⟨rfl, below_threshold 1 t (by decide) ht, below_threshold 0 t (by decide) ht,
         at_or_above 4 t (by decide) (by decide) (by omega), by decide⟩

#print axioms energy_time
#print axioms clustered_vs_spread
end Collective

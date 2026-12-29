import Std

/-!
# When can a fixed history state pay for itself in Nanochat?

Lean 4.19.0, Std only. This file separates information, work and evidence.
The finite-state theorem applies to any response table, including quantized
log odds. The operation counts are for a specified subset of products in the
forward graph, never a model of the wall clock. Experimental constants below
are reported observations and are not postulates about unseen runs.
-/

namespace NanochatScale
set_option autoImplicit false
set_option maxHeartbeats 2000000

section Information
/-- No injection of a longer initial segment of the naturals into a shorter one.
Delete the last source and move the last target into its vacated slot. -/
private theorem slots (n k : Nat) (f : Nat → Nat)
    (bounded : ∀ i, i < n → f i < k)
    (separate : ∀ i j, i < n → j < n → f i = f j → i = j) : n ≤ k := by
  induction k generalizing n f with
  | zero =>
    by_cases h : 0 < n
    · have := bounded 0 h
      omega
    · omega
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      let g := fun i => if f i = k then f n else f i
      have avoid (i : Nat) (hi : i < n) : f i ≠ f n := by
        intro h
        have := separate i n (by omega) (by omega) h
        omega
      have gb (i : Nat) (hi : i < n) : g i < k := by
        have := bounded i (by omega)
        have := bounded n (by omega)
        have := avoid i hi
        unfold g
        split <;> omega
      have gi (i j : Nat) (hi : i < n) (hj : j < n) (h : g i = g j) : i = j := by
        apply separate i j (by omega) (by omega)
        have := avoid i hi
        have := avoid j hj
        unfold g at h
        split at h <;> split at h <;> omega
      exact Nat.succ_le_succ (ih n g gb gi)

/- Q is all local information visible at prediction time, including any
position and local features. The state cannot be helped by a hidden bypass.
A query can also specify which component of a vector response to read. -/
variable {Q : Type}
def represents (y : Nat → Q → Int) (n states : Nat) (eps : Int) : Prop :=
  ∃ (encode : Nat → Nat) (readOut : Nat → Q → Int),
    (∀ i, i < n → encode i < states) ∧
    ∀ i, i < n → ∀ q, y i q - eps ≤ readOut (encode i) q ∧
                       readOut (encode i) q ≤ y i q + eps

def distinguishable (y : Nat → Q → Int) (n : Nat) (eps : Int) : Prop :=
  ∀ i j, i < n → j < n → i ≠ j →
    ∃ q, y i q + 2*eps < y j q ∨ y j q + 2*eps < y i q

/-- If each pair of histories differs by more than twice the tolerance on
some common query, the state count is sharp. Sufficiency allows an arbitrary
decoder. Necessity applies even to a nonlinear decoder. -/
theorem sharp_capacity {y : Nat → Q → Int} {n states : Nat} {eps : Int}
    (pos : 0 ≤ eps) (hd : distinguishable y n eps) :
    represents y n states eps ↔ n ≤ states := by
  constructor
  · rintro ⟨enc, dec, hb, he⟩
    apply slots n states enc hb
    intro i j hi hj same
    apply Classical.byContradiction
    intro neq
    obtain ⟨q,hq⟩ := hd i j hi hj neq
    have h₁ := he i hi q
    have h₂ := he j hj q
    rw [same] at h₁
    omega
  · intro h
    exact ⟨id, y, fun i hi => Nat.lt_of_lt_of_le hi h,
      fun i _ q => by simp only [id]; omega⟩

theorem minimum_bits {y : Nat → Q → Int} {n bits : Nat} {eps : Int}
    (pos : 0 ≤ eps) (hd : distinguishable y n eps) :
    represents y n (2^bits) eps ↔ n ≤ 2^bits := sharp_capacity pos hd

/-- A position can query which history was supplied. In this hard family,
b independent binary choices require at least b bits at fixed accuracy. -/
def ask (i j : Nat) : Int := if i = j then 3 else -3

theorem hard_family (b bits : Nat) :
    represents ask (2^b) (2^bits) 2 ↔ b ≤ bits := by
  have hd : distinguishable ask (2^b) 2 := by
    intro i j _ _ neq
    exact ⟨j, Or.inl (by simp [ask,neq])⟩
  rw [minimum_bits (by decide) hd, Nat.pow_le_pow_iff_right (by decide : 1 < 2)]

/-- A different family with any number of histories and any length of
continuation. Only the parity of the history matters. The decoder multiplies
one sign from the history by one local sign. -/
def signBit (i : Nat) : Int := if i % 2 = 0 then 1 else -1
def task (i q : Nat) : Int := signBit i * signBit q

theorem one_bit_sufficient (n : Nat) : represents task n 2 0 := by
  refine ⟨fun i => i % 2, task, fun i _ => Nat.mod_lt _ (by decide), ?_⟩
  intro i _ q
  simp [task,signBit]

theorem one_bit_necessary {n : Nat} (hn : 2 ≤ n) : ¬ represents task n 1 0 := by
  rintro ⟨enc, dec, b, h⟩
  have b₀ := b 0 (by omega)
  have b₁ := b 1 (by omega)
  have a := h 0 (by omega) 0
  have c := h 1 (by omega) 0
  rw [show enc 1 = enc 0 by omega] at c
  change 1 - 0 ≤ _ ∧ _ ≤ 1 + 0 at a
  change -1 - 0 ≤ _ ∧ _ ≤ -1 + 0 at c
  omega

/-- Two history values give opposite correct binary labels at the same
local input. A normalized one-state predictor with integer masses (a,b)
has joint probability at most 1/4. A correct two-state predictor with
masses (3,1) and (1,3) attains 9/16. With swapped labels it gets only
1/16 versus 4/16 for a fair predictor. The ordering of joint probabilities
is sufficient to order total log loss. -/
theorem likelihood_advantage (a b : Nat) (h : 0 < a+b) :
    16*(a*b) < 9*((a+b)*(a+b)) := by
  have square (x y : Nat) (hle : y ≤ x) : 2*(x*y) ≤ x*x + y*y := by
    have v := Nat.mul_le_mul_left (x-y) hle
    rw [Nat.mul_comm (x-y) y, Nat.mul_comm (x-y) x, Nat.mul_sub,
        Nat.mul_sub, Nat.mul_comm y x] at v
    have := Nat.mul_le_mul_left x hle
    have := Nat.mul_le_mul_right y hle
    omega
  have hs : 2*(a*b) ≤ a*a + b*b := by
    cases Nat.le_total b a with
    | inl u => exact square a b u
    | inr u => simpa only [Nat.mul_comm b a, Nat.add_comm (b*b)] using square b a u
  have hm := Nat.mul_pos h h
  simp only [Nat.add_mul, Nat.mul_add, Nat.mul_comm b a] at hm ⊢
  omega

/-- The same history and query frequencies can yield opposite outcomes
when the correct labels reverse. Repeating observations does not fix it. -/
theorem opposite_outcomes (n : Nat) (hn : 0 < n) :
    1^n < 4^n ∧ 4^n < 9^n := by
  constructor <;> exact Nat.pow_lt_pow_left (by decide) (by omega)

/-- A fixed encoder collision cannot be repaired by retaining further
coordinates, training longer, or replacing only the decoder. -/
theorem collision {H S : Type} (enc : H → S) (readOut : S → Q → Int)
    (h₁ h₂ : H) (q : Q) (same : enc h₁ = enc h₂)
    (a b eps : Int) (apart : a + 2*eps < b) :
    ¬ (readOut (enc h₁) q ≤ a + eps ∧ b - eps ≤ readOut (enc h₂) q) := by
  rw [same]
  omega
end Information

section Attention
/-- Fork's default model width for depth d, head dimension 128, aspect 64. -/
def width (d : Nat) := ((64*d + 127)/128)*128
def dense (d : Nat) := 32768 + d*(12*width d)
def full (d n : Nat) := (n*width d)*(dense d + d*(n+1))
def noAtt (d n : Nat) := (n*width d)*dense d

/-- q=10 is a 10% work cut, q=20 a 5% cut. -/
def saves (q old new : Nat) : Prop := q*new ≤ (q-1)*old
instance (q old new : Nat) : Decidable (saves q old new) :=
  inferInstanceAs (Decidable (q*new ≤ (q-1)*old))

/-- Full causal attention has n(n+1)/2 live pairs. Counting both QK and
probability-times-V costs d*w*n*(n+1) products. The unchanged projections
are 12*w*w per layer and the vocabulary costs 32768*w per token. -/
theorem erased_iff (d n k : Nat) (hd : d > 0) (hn : n > 0) :
    saves (k+1) (full d n) (noAtt d n) ↔ dense d ≤ k*(d*(n+1)) := by
  have hw : 0 < width d := by unfold width; omega
  have hp := Nat.mul_pos hn hw
  unfold saves full noAtt
  rw [Nat.add_sub_cancel, Nat.mul_left_comm (k+1), Nat.mul_left_comm k,
      Nat.mul_le_mul_left_iff hp, Nat.add_mul, Nat.one_mul, Nat.mul_add k]
  omega

/-- A smaller window gives no more removable work. Extra overhead can
only hurt. This is a necessary bound for all such implementations. -/
theorem optimistic_bound {q d n actual candidate : Nat}
    (cap : actual ≤ full d n) (floor : noAtt d n ≤ candidate)
    (pass : saves q actual candidate) : saves q (full d n) (noAtt d n) :=
  Nat.le_trans (Nat.mul_le_mul_left q floor)
    (Nat.le_trans pass (Nat.mul_le_mul_left (q-1) cap))

theorem d4_bounds (n : Nat) (hn : n > 0) :
    (saves 20 (full 4 n) (noAtt 4 n) ↔ 592 ≤ n) ∧
    (saves 10 (full 4 n) (noAtt 4 n) ↔ 1251 ≤ n) := by
  rw [erased_iff 4 n 19 (by decide) hn, erased_iff 4 n 9 (by decide) hn]
  have h : dense 4 = 45056 := by decide
  rw [h]
  omega

/-- Width rounding matters. Depth six is the cheapest dense-to-attention
ratio for this family. We bound all larger depths as well as small ones. -/
theorem dense_lower (d : Nat) : 10069*d ≤ dense d := by
  by_cases small : d < 13
  · have table : ∀ j : Fin 13, 10069*j.val ≤ dense j.val := by decide
    exact table ⟨d,small⟩
  · have h : 10069 ≤ 12*width d := by unfold width; omega
    have le := Nat.mul_le_mul_left d h
    rw [Nat.mul_comm d 10069] at le
    unfold dense
    omega

/-- A minimum over ALL positive depths in the aspect-ratio family,
assuming every attention product could be erased for free. -/
theorem depth_independent (n : Nat) (hn : 0 < n) :
    ((∃ d, 0 < d ∧ saves 20 (full d n) (noAtt d n)) ↔ 529 ≤ n) ∧
    ((∃ d, 0 < d ∧ saves 10 (full d n) (noAtt d n)) ↔ 1118 ≤ n) := by
  have necessary (k d : Nat) (hd : 0 < d)
      (h : saves (k+1) (full d n) (noAtt d n)) : 10069 ≤ k*(n+1) := by
    have u := Nat.le_trans (dense_lower d) ((erased_iff d n k hd hn).mp h)
    rw [Nat.mul_comm 10069, Nat.mul_left_comm k] at u
    exact Nat.le_of_mul_le_mul_left u hd
  have six : dense 6 = 60416 := by decide
  constructor
  · constructor
    · rintro ⟨d,hd,h⟩
      have := necessary 19 d hd h
      omega
    · intro h
      refine ⟨6,by decide,(erased_iff 6 n 19 (by decide) hn).mpr ?_⟩
      rw [six]
      omega
  · constructor
    · rintro ⟨d,hd,h⟩
      have := necessary 9 d hd h
      omega
    · intro h
      refine ⟨6,by decide,(erased_iff 6 n 9 (by decide) hn).mpr ?_⟩
      rw [six]
      omega

/-- Concrete implication for any pattern, at most 512 input positions. -/
theorem short_impossible {d n actual candidate : Nat} (hd : 0 < d)
    (hn : 0 < n) (short : n ≤ 512) (cap : actual ≤ full d n)
    (floor : noAtt d n ≤ candidate) : ¬saves 20 actual candidate := by
  intro h
  have := (depth_independent n hn).1.mp ⟨d,hd,optimistic_bound cap floor h⟩
  omega
end Attention

section Reuse
/-- Anchor zero is the first input. Prediction t uses rows up to t to
predict t+1. There are ceiling(n/s) anchors for every positive stride. -/
def anchors (n s : Nat) := (n+s-1)/s
def lastAnchor (t s : Nat) := t/s*s
theorem causal {n s t : Nat} (hs : 0 < s) (ht : t < n) :
    lastAnchor t s ≤ t ∧ t < lastAnchor t s+s ∧ t/s < anchors n s := by
  have h := Nat.div_mul_le_self t s
  have u := Nat.mod_lt t hs
  have a := Nat.mod_add_div t s
  rw [Nat.mul_comm s] at a
  unfold lastAnchor anchors
  refine ⟨h, by omega, ?_⟩
  rw [Nat.lt_div_iff_mul_lt hs]
  omega

/-- Upper floor(d/2) blocks run at anchors. The remaining blocks run on
all n rows. The readout uses r state coordinates and l local coordinates.
d_model * r * (2+l) per anchor projects to r and emits l slopes plus
an intercept. Per row d_model * 2*l pays for local features and application.
Each active layer uses full causal attention over its own rows. -/
def proposed (d n m r l : Nat) :=
  let w := width d
  let upper := d / 2
  let lower := d - upper
  (n*w)*(32768 + 2*l + lower*(12*w+(n+1))) +
  (m*w)*(r*(2+l) + upper*(12*w+(m+1)))
def cost (d n s : Nat) := proposed d n (anchors n s) 32 8

/-- Simpler units for the d4 case. -/
theorem reduce_four (n m : Nat) :
    full 4 n = 512*(n*(22530+2*n)) ∧
    proposed 4 n m 32 8 = 512*(n*(19465+n)+m*(3233+m)) := by
  have w : width 4 = 256 := by decide
  simp only [full,dense,proposed,w,show 4/2 = (2:Nat) by decide,
    show 4-2 = (2:Nat) by decide]
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one]
  simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  simp only [← Nat.mul_assoc]
  constructor <;> omega

theorem ten_percent (n m : Nat) :
    saves 10 (full 4 n) (proposed 4 n m 32 8) ↔
    10*(m*(3233+m)) ≤ n*(8120+8*n) := by
  unfold saves
  rw [(reduce_four n m).1, (reduce_four n m).2]
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
  simp only [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc]
  simp only [← Nat.mul_assoc]
  omega

theorem five_percent (n m : Nat) :
    saves 20 (full 4 n) (proposed 4 n m 32 8) ↔
    20*(m*(3233+m)) ≤ n*(38770+18*n) := by
  unfold saves
  rw [(reduce_four n m).1, (reduce_four n m).2]
  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_assoc]
  simp only [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc]
  simp only [← Nat.mul_assoc]
  omega

theorem complete (s m : Nat) (hs : 0 < s) : anchors (s*m) s = m := by
  unfold anchors
  apply Nat.le_antisymm
  · rw [Nat.div_le_iff_le_mul hs,Nat.mul_comm m s]
    omega
  · rw [Nat.le_div_iff_mul_le hs,Nat.mul_comm m s]
    omega

theorem complete_ten (s m : Nat) (hs : 0 < s) (hm : 0 < m) :
    saves 10 (full 4 (s*m)) (cost 4 (s*m) s) ↔
    10*(3233+m) ≤ s*(8120 + 8*(s*m)) := by
  unfold cost
  rw [complete s m hs, ten_percent, Nat.mul_left_comm 10 m, Nat.mul_assoc s m,
      Nat.mul_left_comm s m, Nat.mul_le_mul_left_iff hm]

theorem complete_five (s m : Nat) (hs : 0 < s) (hm : 0 < m) :
    saves 20 (full 4 (s*m)) (cost 4 (s*m) s) ↔
    20*(3233+m) ≤ s*(38770 + 18*(s*m)) := by
  unfold cost
  rw [complete s m hs, five_percent, Nat.mul_left_comm 20 m, Nat.mul_assoc s m,
      Nat.mul_left_comm s m, Nat.mul_le_mul_left_iff hm]

/-- Exact, all complete block counts. A stride of one pays for a redundant
readout. A 10% cut needs 1464 tokens at stride 2, 387 at stride 3, or any
positive multiple at stride >=4. Partial blocks use ten_percent instead. -/
theorem complete_minima (s m : Nat) (hs : 0 < s) (hm : 0 < m) :
    (saves 20 (full 4 (s*m)) (cost 4 (s*m) s) ↔ 2 ≤ s) ∧
    (saves 10 (full 4 (s*m)) (cost 4 (s*m) s) ↔
      (s = 2 ∧ 1464 ≤ s*m) ∨ (s = 3 ∧ 387 ≤ s*m) ∨ 4 ≤ s) := by
  rw [complete_ten s m hs hm,complete_five s m hs hm]
  by_cases h : 4 ≤ s
  · have u := Nat.mul_le_mul_right m h
    have v := Nat.mul_le_mul_right (38770 + 18*(s*m)) h
    have w := Nat.mul_le_mul_right (8120 + 8*(s*m)) h
    omega
  · have hh : s = 1 ∨ s = 2 ∨ s = 3 := by omega
    rcases hh with h1|h2|h3 <;> subst s <;> omega

/-- Partial blocks matter. Rounding up after a just-passing length can
cause a new miss. -/
theorem partial_blocks : saves 10 (full 4 387) (cost 4 387 3) ∧
    ¬saves 10 (full 4 388) (cost 4 388 3) ∧
    saves 10 (full 4 512) (cost 4 512 3) := by decide

/-- Check the first passing parameter, including every smaller positive
value. The predicate need not be monotone. -/
def first (p : Nat → Prop) (k : Nat) := p k ∧ ∀ j : Fin k, 0 < j.val → ¬p j.val
instance (p : Nat → Prop) [DecidablePred p] (k : Nat) : Decidable (first p k) := by
  unfold first
  infer_instance

theorem min_stride :
    first (fun s => saves 20 (full 4 512) (cost 4 512 s)) 2 ∧
    first (fun s => saves 10 (full 4 512) (cost 4 512 s)) 3 ∧
    first (fun s => saves 10 (full 4 159) (cost 4 159 s)) 4 ∧
    first (fun s => saves 10 (full 4 2048) (cost 4 2048 s)) 2 := by decide

/-- First passing depth using width rounded to 128, top floor(d/2)
layers at anchors, bottom ceil(d/2) layers at all positions. -/
theorem min_depth :
    first (fun d => saves 20 (full d 512) (cost d 512 2)) 4 ∧
    first (fun d => saves 10 (full d 512) (cost d 512 2)) 6 ∧
    first (fun d => saves 20 (full d 512) (cost d 512 4)) 3 ∧
    first (fun d => saves 10 (full d 512) (cost d 512 4)) 4 := by decide

/-- For the short-window sensitivity check a window of w admits w prior
keys plus self. Subtract the causal triangle beyond the window, in units
of one channel for QK and weighted V together. -/
def edges (n w : Nat) := n*(n+1) - (n-w-1)*(n-w)
def win (n : Nat) := ((n+511)/512)*128
def ssslBase (n : Nat) :=
  256*(n*dense 4 + 3*edges n (win n) + n*(n+1))
def ssslReuse (n s : Nat) :=
  let m := anchors n s
  256*(n*(32768+16+2*12*256) + 2*edges n (win n) +
    m*(320+2*12*256) + edges m (win n / s) + m*(m+1))

theorem min_sssl :
    win 512 = 128 ∧ win 2048 = 512 ∧
    first (fun s => saves 20 (ssslBase 512) (ssslReuse 512 s)) 2 ∧
    first (fun s => saves 10 (ssslBase 512) (ssslReuse 512 s)) 3 ∧
    first (fun s => saves 10 (ssslBase 2048) (ssslReuse 2048 s)) 2 ∧
    ¬saves 10 (ssslBase 512) (ssslReuse 512 3 + 100000) := by decide

/-- Fixed readout dimensions except for the remote rank. Rank can be
too large to fit the budget, independent of any predictive benefit. -/
theorem rank_limit (r : Nat) :
    (saves 10 (full 4 512) (proposed 4 512 128 r 8) ↔ r ≤ 337) := by
  have f : full 4 512 = 6174539776 := by decide
  unfold saves proposed
  rw [f]
  have w : width 4 = 256 := by decide
  rw [w]
  dsimp
  omega
end Reuse

section Original
/-- One fixed readout per 32 predictions. Fold the 32 remote coefficients
into eight slopes and an intercept, one per output, then multiply by eight
local features at every row. We give this old design *all* its attention
products back, and ignore replay, PCA and all other extra work. Assume one
such readout for every row, as a hypothetical all-label pretraining variant. -/
def vocabCharge := (32*(8+1) + 32*8)*32768
def originalFloor (m : Nat) := noAtt 4 (32*m) + m*vocabCharge

theorem original_thresholds (m : Nat) (hm : 0 < m) :
    (originalFloor m < full 4 (32*m) ↔ 17 ≤ m) ∧
    (saves 20 (full 4 (32*m)) (originalFloor m) ↔ 37 ≤ m) ∧
    (saves 10 (full 4 (32*m)) (originalFloor m) ↔ 58 ≤ m) := by
  have h : full 4 (32*m) = m*(369131520 + 1048576*m) := by
    rw [(reduce_four (32*m) m).1]
    simp only [Nat.mul_add, Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc]
  have g : originalFloor m = m*386924544 := by
    unfold originalFloor noAtt vocabCharge
    rw [show width 4 = 256 by decide, show dense 4 = 45056 by decide]
    omega
  unfold saves
  rw [h,g,Nat.mul_lt_mul_left hm,Nat.mul_left_comm 20 m,
    Nat.mul_left_comm (20-1) m,Nat.mul_le_mul_left_iff hm,Nat.mul_left_comm 10 m,
    Nat.mul_left_comm (10-1) m,Nat.mul_le_mul_left_iff hm]
  omega
/- SSSL case with the configured maximum sequence length set to the
tested length. Only complete 32-token blocks. A step in window size at
3072 -> 3104 changes the bound. These are necessary thresholds only. -/
set_option maxRecDepth 8192 in
theorem original_sssl :
    first (fun m => originalFloor m < ssslBase (32*m)) 27 ∧
    first (fun m => saves 20 (ssslBase (32*m)) (originalFloor m)) 62 ∧
    first (fun m => saves 10 (ssslBase (32*m)) (originalFloor m)) 97 ∧
    ¬saves 10 (ssslBase 2048) (originalFloor 64) := by decide

theorem sssl_2048 :
    515 * ssslBase 2048 ≤ 10000*(ssslBase 2048 - originalFloor 64) ∧
    10000*(ssslBase 2048 - originalFloor 64) < 516 * ssslBase 2048 := by decide
end Original

section EndToEnd
/-- c₀ and c₁ must be in the same units. In the realistic interpretation
they include forward/backward, optimizer, data and synchronization. K is
extra one-off work. The number of steps in each run is determined by the
same held-out quality target, externally. -/
def reaches (q c₀ c₁ b v K : Nat) : Prop := saves q (b*c₀) (v*c₁+K)
theorem allowable_steps {q c₀ c₁ b v K : Nat} (hq : 0 < q) (hc : 0 < c₁) :
    reaches q c₀ c₁ b v K ↔
    q*K ≤ (q-1)*(b*c₀) ∧ v ≤ ((q-1)*(b*c₀)-q*K)/(q*c₁) := by
  unfold reaches saves
  rw [Nat.le_div_iff_mul_le (Nat.mul_pos hq hc), Nat.mul_add q, Nat.mul_left_comm v q]
  omega

/-- A 10% work cut can withstand only 18 extra updates per 1000 at
stride four. These step costs are modeled forward products only. -/
theorem tolerance (v : Nat) :
    (reaches 10 (full 4 512) (cost 4 512 3) 1000 v 0 ↔ v ≤ 1004) ∧
    (reaches 10 (full 4 512) (cost 4 512 4) 1000 v 0 ↔ v ≤ 1018) ∧
    (reaches 20 (full 4 512) (cost 4 512 4) 1000 v 0 ↔ v ≤ 1074) := by
  rw [allowable_steps (by decide) (by decide), allowable_steps (by decide) (by decide),
    allowable_steps (by decide) (by decide)]
  simp only [Nat.mul_zero, Nat.zero_le, true_and]
  exact ⟨Iff.rfl,Iff.rfl,Iff.rfl⟩

/-- An explicit connection between a sufficient statistic and equal
quality. The reference correction and local input are expressed on the
same hidden channels. Equality propagates even through nonlinear
normalization, output projection, softcap, and scoring if they are shared.
This identity does not imply trained parameters have the required form. -/
theorem reusable {H X D O : Type}
    (encode : H → Int) (feature : X → Int) (intercept slope : D → Int)
    (localState : X → D → Int) (reference : H → X → D → Int)
    (post : (D → Int) → O)
    (factor : ∀ h x j, reference h x j - localState x j =
      encode h * (intercept j + slope j * feature x)) (h : H) :
    let b := fun j => encode h * intercept j
    let w := fun j => encode h * slope j
    ∀ x, post (fun j => localState x j + b j + w j * feature x) =
         post (reference h x) := by
  intro b w x
  apply congrArg post
  funext j
  have hz := factor h x j
  rw [Int.mul_add, ← Int.mul_assoc] at hz
  unfold b w
  omega

/-- Simultaneous nonconstant witness under the d4 work model. The upper
prediction depends on both history and local input. At each block we
compute a scalar slope just once. Zero padding unused channels is allowed.
The theorem concerns representable responses, not SGD or learned weights. -/
theorem witness (out : Int → Int) :
    saves 10 (full 4 512) (cost 4 512 4) ∧
    (∀ i, ∃ cachedSlope : Int, ∀ q, out (cachedSlope * signBit q) = out (task i q)) ∧
    ¬represents task 2 1 0 := by
  refine ⟨by decide,fun i => ⟨signBit i,fun _ => rfl⟩,one_bit_necessary (by decide)⟩
end EndToEnd

section Quality
/-- For each observed target, keep its unnormalized positive mass and
the total over all vocabulary items. Integer weights can represent
rational probabilities exactly. The totals must actually be computed. -/
structure Mass where
  gold : Nat
  total : Nat
  valid : 0 < gold ∧ gold ≤ total
structure Pair where
  refM : Mass
  approxM : Mass

def numerator (x : Pair) := x.approxM.gold*x.refM.total
def denominator (x : Pair) := x.refM.gold*x.approxM.total

/-- Full row normalization matters even when the target score rises. -/
def controlled (x : Pair) := 200*denominator x ≤ 201*numerator x

/-- If a readout lowers no target mass by more than 1/401 and inflates
no row total by more than 1/401 relative to the reference, then its
normalized likelihood ratio is at least 200/201. This is sufficient only.
The two inequalities require both models to use a common mass scale. -/
theorem mass_control (x : Pair)
    (gold : 400*x.refM.gold ≤ 401*x.approxM.gold)
    (row : 401*x.approxM.total ≤ 402*x.refM.total) : controlled x := by
  have a := Nat.mul_le_mul_right x.approxM.total gold
  have b := Nat.mul_le_mul_left x.approxM.gold row
  rw [Nat.mul_assoc,Nat.mul_assoc] at a
  rw [Nat.mul_left_comm,Nat.mul_left_comm x.approxM.gold 402] at b
  unfold controlled denominator numerator
  omega

def product (f : Pair → Nat) : List Pair → Nat
  | [] => 1
  | x::xs => f x * product f xs

/-- Exact finite likelihood certificate. Taking logs externally, the
mean excess loss is at most log(201/200) < 0.005 nats for a nonempty
sample. Common mass scales may vary across positions. -/
theorem block_quality (xs : List Pair) (ok : ∀ x ∈ xs, controlled x) :
    200^xs.length * product denominator xs ≤
    201^xs.length * product numerator xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    have a := ok x (by simp)
    have b := ih (fun y hy => ok y (by simp [hy]))
    unfold controlled at a
    rw [List.length_cons, Nat.pow_succ, Nat.pow_succ, product, product,
        Nat.mul_mul_mul_comm (200^xs.length) 200 (denominator x),
        Nat.mul_mul_mul_comm (201^xs.length) 201 (numerator x)]
    simpa only [Nat.mul_assoc,Nat.mul_left_comm,Nat.mul_comm] using Nat.mul_le_mul a b

/-- A direct joint certificate. Use the same evaluated labels and a full
stride-four training sequence. The second premise is a testable condition,
not a conclusion about Nanochat. -/
theorem quality_and_work (xs : List Pair) (count : xs.length = 512)
    (ok : ∀ x ∈ xs, controlled x) :
    saves 10 (full 4 xs.length) (cost 4 xs.length 4) ∧
    200^xs.length * product denominator xs ≤
    201^xs.length * product numerator xs := by
  exact ⟨by rw [count]; decide, block_quality xs ok⟩
end Quality

section Observations
/-- Study 09, on its 512 evaluation documents. Reported means in
millionths of a nat. Even an oracle allowed to take the best of the
reported *aggregate methods* in each band misses a proposed 0.005-nat
noninferiority budget. This is not a per-example oracle. -/
def whole : List Nat := [6116571,6095762,6104100,6109374,6112250,6114619]
def late : List Nat := [6136043,6121108,6125770,6130592,6133051,6135126]
theorem evaluation :
    (∀ a ∈ whole, 6052074 + 43688 ≤ a) ∧
    (∀ b ∈ late, 6095842 + 25266 ≤ b) ∧
    6095762 ∈ whole ∧ 6121108 ∈ late := by
  simp [whole,late]

/-- Individual means each rounded to nearest micro-nat. Errors are scaled
by two. Even best-case rounding of two numbers cannot close these gaps. -/
theorem robust_failure (a b e₁ e₂ : Int)
    (gap : b+25266 ≤ a) (u : -1 ≤ e₁ ∧ e₁ ≤ 1) (v : -1 ≤ e₂ ∧ e₂ ≤ 1) :
    2*b+e₂+2*5000 < 2*a+e₁ := by omega

/-- At the same comparison point, the fixed rank 32 score would need to
save at least 0.0008515 extra nats per late position to recover 50% of
the reset-to-full gap, and 0.024928 extra to come within 0.005 of full.
The second gate is deliberately stronger. Neither computes a CI. -/
theorem late_targets (extra : Int) :
    (2*(6125770-extra) ≤ 6153995+6095842 ↔ 1703 ≤ 2*extra) ∧
    (6125770-extra ≤ 6095842+5000 ↔ 24928 ≤ extra) := by omega

/-- Intervals reported in studies 08 and 09, in thousandths of a
percentage point. Both rank-32 late intervals straddle the 50% gate.
The study 09 rank-512 interval is wholly below it. -/
theorem reported_intervals :
    (48275 : Nat) < 50000 ∧ 50000 < 62980 ∧ 41970 < 50000 ∧
    50000 < 55790 ∧ 39200 < 50000 := by decide
end Observations
end NanochatScale

import Std

/-!
# Cold block scoring with a fixed remote state
Lean 4.19, no Mathlib. This file treats arithmetic work, exact linear algebra,
and a finite experimental decision separately. No hardware or quality law
is postulated. Integer equalities also apply after clearing common rational
denominators. The identities do not claim bitwise floating point equality.
-/
namespace Readout
set_option autoImplicit false
set_option maxHeartbeats 1000000

section Algebra
variable {I J : Type}
def total (is : List I) (f : I → Int) : Int := (is.map f).sum

theorem add_over (is : List I) (f g : I → Int) :
    total is (fun i => f i + g i) = total is f + total is g := by
  induction is with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    rw [ih]
    omega

theorem scale_over (is : List I) (f : I → Int) (k : Int) :
    total is (fun i => f i * k) = total is f * k := by
  induction is with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    rw [ih, Int.add_mul]

theorem swap (is : List I) (js : List J) (f : I → J → Int) :
    total is (fun i => total js (f i)) =
    total js (fun j => total is (fun i => f i j)) := by
  induction is with
  | nil =>
    simp only [total, List.map_nil, List.sum_nil]
    induction js with
    | nil => rfl
    | cons x xs ih => simpa using ih
  | cons i is ih =>
    change total js (f i) + total is (fun i => total js (f i)) =
      total js (fun j => f i j + total is (fun i => f i j))
    rw [ih, add_over]

/-- One arbitrary output channel. b contains the intercept, bucket offset
and optionally the base score. Feature products form the original design. -/
def direct (rs : List I) (ls : List J) (h a : I → Int) (x c : J → Int)
    (w : I → J → Int) (b : Int) :=
  b + total rs (fun i => a i * h i) + total ls (fun j =>
    c j * x j + total rs (fun i => w i j * (h i * x j)))

/-- The inner sum and the remote bias depend on history alone.
Store one slope per local coordinate, then reuse it for the whole block. -/
def cached (rs : List I) (ls : List J) (h a : I → Int) (x c : J → Int)
    (w : I → J → Int) (b : Int) :=
  b + total rs (fun i => a i * h i) +
    total ls (fun j => (c j + total rs (fun i => w i j * h i)) * x j)

theorem exact_cache (rs : List I) (ls : List J) (h a : I → Int) (x c : J → Int)
    (w : I → J → Int) (b : Int) :
    direct rs ls h a x c w b = cached rs ls h a x c w b := by
  unfold direct cached
  congr 1
  apply congrArg (total ls)
  funext j
  rw [Int.add_mul, ← scale_over]
  simp only [Int.mul_assoc]

/-- p is one row of ANY fixed linear fit applied identically to each
response column, e.g. a ridge prediction map. e is the full-minus-replay
hidden residual, w is one row of the frozen unembedding. Fitting hidden
residuals and then projecting matches fitting raw pre-tanh logit residuals.
This does NOT prove equivalence to a fit on post-tanh logits. -/
theorem fit_then_project (samples : List I) (dims : List J) (p : I → Int)
    (e : I → J → Int) (w : J → Int) :
    total dims (fun j => total samples (fun i => e i j * p i) * w j) =
    total samples (fun i => total dims (fun j => e i j * w j) * p i) := by
  simp only [← scale_over]
  rw [swap]
  simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

/-- A correction living in hidden space is restricted. Two outputs with
equal projection rows receive identical raw corrections, even if an
unconstrained vocabulary correction asks for opposite signs. -/
theorem expressivity_limit (dims : List J) (u v d : J → Int) (h : u = v) :
    ¬(total dims (fun j => d j * u j) = 1 ∧
      total dims (fun j => d j * v j) = -1) := by
  subst v
  omega
end Algebra

section Work
/-- Scalar multiplications by continuous-feature weights, per output.
Common bias and bucket lookups are additions. Direct omits feature
construction, giving the direct implementation the benefit of that omission. -/
def naive (r l t : Nat) := t * (r + l + r*l)
def cache (r l t : Nat) := r * (1+l) + t*l

theorem savings_identity (r l t : Nat) :
    naive r l t + r*(1+l) = cache r l t + t*(r*(1+l)) := by
  unfold naive cache
  simp only [Nat.mul_add, Nat.mul_one]
  omega

theorem cache_strict (r l t : Nat) (hr : 0 < r) (ht : 1 < t) :
    cache r l t < naive r l t := by
  have h := Nat.mul_lt_mul_of_pos_right ht (Nat.mul_pos hr (show 0 < 1+l by omega))
  rw [Nat.one_mul] at h
  have := savings_identity r l t
  omega

theorem counts : naive 32 8 32 = 9472 ∧ cache 32 8 32 = 544 ∧
    1741 * cache 32 8 32 < 100 * naive 32 8 32 ∧
    100 * naive 32 8 32 < 1742 * cache 32 8 32 := by decide

/-- Even favorable steady-state accounting fails. Each query can drop at
most 119 keys in each layer. A query-key dot and the subsequent weighted
value sum cost d multiplications apiece. This compares to ordinary attention
already using the retained history, on these query rows only. -/
def attentionSaved (t : Nat) := t * (2*4*256*119)
theorem no_amortization (r t : Nat) (ht : 0 < t) :
    attentionSaved t < cache r 8 t * 32768 := by
  unfold attentionSaved cache
  omega

/-- Idealized MHA with 4d² projections and 8d² MLP weights per layer,
and a causal triangle of 2d attention work per live query-key pair.
This is a selected-work count, not a runtime or FLOP measurement. -/
def tri (n : Nat) := n*(n+1)/2
def layer (n : Nat) := n*12*256*256 + 2*256*tri n
def trunk (n depth : Nat) := depth*layer n
def vocab := 32*256*32768
def full := trunk 159 4 + vocab
def split (depth : Nat) := trunk 120 depth + trunk 40 4 + vocab
def pca (r : Nat) := 512*r + 32*256*8
def old (r : Nat) := split 4 + pca r + cache r 8 32 * 32768
def hidden (depth r : Nat) := split depth + pca r + cache r 8 32 * 256

theorem cold_budget :
    full = 794656768 ∧ split 4 = 788299776 ∧
    full = split 4 + 6356992 ∧ old 32 = 806207488 ∧
    full < old 32 ∧ hidden 4 32 = 788520960 ∧
    hidden 3 32 = 690432000 ∧ hidden 2 32 = 592343040 := by decide

/-- Even a free correction cannot save 1% on the four-layer split. -/
theorem free_limit (overhead : Nat) :
    99 * full < 100 * (split 4 + overhead) := by
  have h : 99 * full < 100 * split 4 := by decide
  omega

/-- Charge attention in just one full-window baseline layer, permitting
any shorter windows in the other three. The candidate pays full triangles.
The 10% work cut holds at depth 3 for all listed ranks. -/
def baselineFloor := 159*4*12*256*256 + vocab + 512*tri 159
theorem cut_three (r baseline : Nat) (hr : r ≤ 512) (hb : baselineFloor ≤ baseline) :
    10*hidden 3 r ≤ 9*baseline := by
  have h : baselineFloor = 775118848 := by decide
  have he : hidden 3 r = 690341888 + 2816*r := by
    unfold hidden pca cache
    have hs : split 3 = 690210816 := by decide
    omega
  omega

theorem cut_two (r baseline : Nat) (hr : r ≤ 512) (hb : baselineFloor ≤ baseline) :
    5*hidden 2 r ≤ 4*baseline := by
  have h : baselineFloor = 775118848 := by decide
  have hs : split 2 = 592121856 := by decide
  unfold hidden pca cache
  omega

/-- At fixed 32/8 geometry, how much OTHER work, measured in the same
units, can be charged to the three-layer candidate? -/
theorem allowance (extra : Nat) :
    (10*(hidden 3 32 + extra) ≤ 9*full ↔ extra ≤ 24759091) := by
  have h : hidden 3 32 = 690432000 := by decide
  have f : full = 794656768 := by decide
  omega

/-- Both score 32 targets. No repeated charging of the prefix output head.
Training on all 159 targets changes the task, so this is no training claim. -/
theorem prediction_alignment (k : Nat) (hk : k < 32) :
    127 + k < 159 ∧ 8 + k < 40 ∧ 127 + k + 1 = 128 + k ∧
    (8 + k) + 119 + 1 = 128 + k ∧ 119 < 120 + k := by omega
end Work

section Training
/-- Equal-target forward accounting for ordinary pretraining. Keep all n
output projections. The all-long causal attention triangle is an upper
bound on removable attention, and is used to favor the proposed method. -/
def fixedPerRow := 4*12*256*256 + 256*32768
def trainDense (n : Nat) := n*fixedPerRow
def trainFull (n : Nat) := trainDense n + n*(1024*(n+1))

/-- With d4/256, V=32768, an unchanged dense trunk and output, even removing
ALL attention for free cannot reach 10% work saved below 1251 tokens.
This is a necessary condition, not a prediction of a crossover. -/
theorem attention_ceiling (n : Nat) (hn : 0 < n) :
    (10*trainDense n ≤ 9*trainFull n ↔ 1251 ≤ n) := by
  have hm : 10*trainDense n = n*(10*fixedPerRow) := by
    unfold trainDense
    rw [Nat.mul_left_comm]
  have hf : 9*trainFull n = n*(9*(fixedPerRow+1024*(n+1))) := by
    unfold trainFull trainDense
    rw [← Nat.mul_add, Nat.mul_left_comm]
  rw [hm, hf, Nat.mul_le_mul_left_iff hn]
  unfold fixedPerRow
  omega

/-- If preserving full-model prefix predictions, one economical way to
restore all labels runs the full prefix on rows 0..126 and reuses its
intermediate remote states. Replay still requires 40 local rows. The
unembedding is applied on exactly 127 + 32 rows. No correction charged. -/
def equalTargets := trunk 127 4 + trunk 40 4 + 159*256*32768

theorem matched_targets :
    trainFull 159 = trunk 159 4 + 159*256*32768 ∧
    trainFull 159 = 1860009984 ∧ equalTargets = 1877450752 ∧
    equalTargets = trainFull 159 + 17440768 ∧
    985 * trainFull 159 < 1000 * trainDense 159 := by decide
end Training
#print axioms attention_ceiling
#print axioms matched_targets

#print axioms exact_cache
#print axioms fit_then_project
#print axioms expressivity_limit
#print axioms cache_strict
#print axioms counts
#print axioms no_amortization
#print axioms cold_budget
#print axioms free_limit
#print axioms cut_three
#print axioms cut_two
#print axioms allowance
#print axioms prediction_alignment
end Readout



/-! Decision boundary for the frozen, depth-two remote / depth-four local
experiment. Inputs to the final gate are conservative lower endpoints of
paired contrasts, not population truths. The bootstrap itself is external. -/
namespace Decision
set_option autoImplicit false

/-- All losses in billionths of a nat per token. A sample is a window mean
within one paired resample. Useful is defined only for a positive full gap. -/
structure Window where
  reset : Int
  full : Int
  test : Int

def gap (w : Window) := w.reset - w.full
def saved (w : Window) := w.reset - w.test
def wholeMargin (w : Window) := w.reset + 4*w.full - 5*w.test
def lateMargin (w : Window) := w.reset + w.full - 2*w.test
def qualityMargin (w : Window) := 5000000 + w.full - w.test

theorem whole_test (w : Window) :
    (0 < gap w ∧ 0 ≤ wholeMargin w) ↔
    (w.full < w.reset ∧ 4 * gap w ≤ 5 * saved w) := by
  unfold gap wholeMargin saved
  omega

theorem late_test (w : Window) :
    (0 < gap w ∧ 0 ≤ lateMargin w) ↔
    (w.full < w.reset ∧ gap w ≤ 2 * saved w) := by
  unfold gap lateMargin saved
  omega

/-- Given conservative integer endpoints for losses, the lower bound
on any of the three margins stays safe. -/
theorem conservative (w z : Window) (r : z.reset ≤ w.reset)
    (f : z.full ≤ w.full) (m : w.test ≤ z.test) :
    wholeMargin z ≤ wholeMargin w ∧ lateMargin z ≤ lateMargin w ∧
    qualityMargin z ≤ qualityMargin w := by
  unfold wholeMargin lateMargin qualityMargin
  omega

/-- Retaining half the gain does not make the readout competitive at an
absolute 0.005-nat loss budget. These inputs are the rounded late-window
table from study 08. No resampling of unavailable observations is assumed. -/
def previous : Window := ⟨6076676000, 6019131000, 6044825000⟩

theorem previous_point :
    gap previous = 57545000 ∧ lateMargin previous = 6157000 ∧
    previous.test - previous.full = 25694000 ∧
    qualityMargin previous = -20694000 ∧
    (48275 : Int) < 50000 ∧ (50000 : Int) < 62980 := by decide

/-- Any new head reaching the stricter loss budget at the same two baseline
means must recover more than 91% of the original gap on that window. -/
theorem necessary_recovery (w : Window) (h : gap w = 57545000)
    (ok : 0 ≤ qualityMargin w) : 91 * gap w < 100 * saved w := by
  unfold saved qualityMargin gap at *
  omega

def timeMargin (base candidate : Int) := 9*base - 10*candidate
theorem time_test (base candidate : Int) :
    0 ≤ timeMargin base candidate ↔ base ≤ 10*(base-candidate) := by
  unfold timeMargin
  omega

/-- Calibration or a new kernel can be charged separately. Total time
includes fitting exactly once. A warm win alone cannot certify this. -/
theorem net_time (n base candidate setup : Int) :
    10*(setup + n*candidate) ≤ 9*(n*base) ↔
    10*setup ≤ n*timeMargin base candidate := by
  unfold timeMargin
  rw [Int.mul_sub, Int.mul_left_comm n 9, Int.mul_left_comm n 10]
  omega

/-- Linear margins aggregate under paired resampling, including repeated rows. -/
def combine (w z : Window) : Window :=
  ⟨w.reset + z.reset, w.full + z.full, w.test + z.test⟩

theorem aggregate (ws : List Window) :
    let pooled := ws.foldr combine ⟨0,0,0⟩
    gap pooled = (ws.map gap).sum ∧
    wholeMargin pooled = (ws.map wholeMargin).sum ∧
    lateMargin pooled = (ws.map lateMargin).sum ∧
    (ws.map qualityMargin).sum = qualityMargin pooled + (ws.length : Int)*5000000 - 5000000 := by
  induction ws with
  | nil => decide
  | cons w ws ih =>
    simp only [List.foldr_cons,List.map_cons,List.sum_cons,List.length_cons,
               combine,gap,wholeMargin,lateMargin,qualityMargin] at *
    omega

/-- Lower endpoints, from independent timing blocks and paired evaluation
documents. The last five fields measure improvement over controls
on late tokens. Both quality margins include the absolute loss allowance. -/
structure Bounds where
  time : Int
  gapAll : Int
  gapLate : Int
  recoveryAll : Int
  recoveryLate : Int
  qualityAll : Int
  qualityLate : Int
  replay : Int
  additive : Int
  staticHead : Int
  unrelated : Int
  swapped : Int
  deriving Repr

def eligible (b : Bounds) : Bool :=
  b.time >= 0 && b.gapAll > 0 && b.gapLate > 0 &&
  b.recoveryAll >= 0 && b.recoveryLate >= 0 &&
  b.qualityAll >= 0 && b.qualityLate >= 0 &&
  b.replay > 0 && b.additive > 0 && b.staticHead > 0 &&
  b.unrelated > 0 && b.swapped > 0

theorem gate_iff (b : Bounds) :
    eligible b = true ↔
    0 ≤ b.time ∧ 0 < b.gapAll ∧ 0 < b.gapLate ∧
    0 ≤ b.recoveryAll ∧ 0 ≤ b.recoveryLate ∧
    0 ≤ b.qualityAll ∧ 0 ≤ b.qualityLate ∧
    0 < b.replay ∧ 0 < b.additive ∧ 0 < b.staticHead ∧
    0 < b.unrelated ∧ 0 < b.swapped := by
  simp [eligible, and_assoc]

theorem no_compensation (b : Bounds)
    (miss : b.time < 0 ∨ b.qualityLate < 0 ∨ b.staticHead ≤ 0 ∨ b.gapAll ≤ 0) :
    eligible b = false := by
  cases h : eligible b with
  | false => rfl
  | true =>
    have := (gate_iff b).mp h
    omega

/-- The empirical verdict is restricted to one prespecified trained run.
No exploratory sweep or random-model control can promote a candidate. -/
def promote (trained : Bool) (depth rank nfit neval : Nat) (b : Bounds) : Bool :=
  trained && depth == 2 && rank == 32 && nfit == 1024 && neval == 2048 && eligible b

theorem only_primary (trained : Bool) (d r n m : Nat) (b : Bounds)
    (p : promote trained d r n m b = true) :
    trained = true ∧ d = 2 ∧ r = 32 ∧ n = 1024 ∧ m = 2048 ∧ eligible b = true := by
  simpa [promote, and_assoc] using p

theorem proxy_never_promoted (d r n m : Nat) (b : Bounds) :
    promote false d r n m b = false := by rfl

#print axioms whole_test
#print axioms late_test
#print axioms conservative
#print axioms previous_point
#print axioms necessary_recovery
#print axioms time_test
#print axioms net_time
#print axioms aggregate
#print axioms gate_iff
#print axioms no_compensation
#print axioms only_primary
#print axioms proxy_never_promoted
end Decision

open Decision
set_option maxRecDepth 8192
def baseTimes : List Int := [577233957, 677426160, 832955078, 711658962, 714319316, 589588634, 648475345, 603090751, 1008050739, 974033177, 887786161, 867708902, 481937990, 562986995, 513397257, 628536557, 643837417, 598153622, 599219977, 563045410, 544988117, 591340538, 649449914, 498554652, 606257090, 478241515, 509297352, 584355461, 971522501, 784884830, 793029530, 589505989, 498522682, 493166834, 480877348, 537581018, 498037522, 484387255, 487210519, 482377584]
def variant3 : List Int := [721335646, 517162858, 638891797, 845950610, 482340735, 654121976, 485246329, 675125009, 682111785, 723885170, 638934563, 573233418, 436904185, 470879716, 447463427, 570316505, 814432434, 533604394, 438859608, 438091294, 467757875, 463888312, 735825187, 437386255, 477644911, 573603302, 437804020, 560833705, 702939325, 777527097, 729687457, 478416740, 514553056, 443243524, 513303426, 439772002, 437636126, 445425204, 442002449, 456865947]
theorem time_3 : baseTimes.length = 40 ∧ variant3.length = 40 ∧
    timeMargin baseTimes.sum variant3.sum = 3973202132 := by decide
theorem saved_3 : (1157 : Int) * baseTimes.sum ≤ 10000*(baseTimes.sum-variant3.sum) ∧
    10000*(baseTimes.sum-variant3.sum) < (1158 : Int) * baseTimes.sum := by decide
#print axioms time_3
#print axioms saved_3
def variant2 : List Int := [546143317, 511854883, 553826417, 643097293, 493865018, 427326872, 427072765, 421911065, 668769935, 683948992, 644333371, 656273963, 396704238, 399468113, 631542173, 513111422, 442913378, 657049411, 415960625, 383917917, 385518155, 434048371, 843923866, 622718506, 376877294, 380552976, 475693727, 423988154, 613126296, 724655306, 665046665, 410133318, 404012347, 419570087, 383004007, 413276072, 408460662, 394218321, 455211777, 454510289]
theorem time_2 : baseTimes.length = 40 ∧ variant2.length = 40 ∧
    timeMargin baseTimes.sum variant2.sum = 25146902282 := by decide
theorem saved_2 : (1996 : Int) * baseTimes.sum ≤ 10000*(baseTimes.sum-variant2.sum) ∧
    10000*(baseTimes.sum-variant2.sum) < (1997 : Int) * baseTimes.sum := by decide
#print axioms time_2
#print axioms saved_2
def variant4 : List Int := [586130321, 503524537, 735404449, 703469845, 501752525, 562179460, 555028054, 612663909, 649398284, 803949555, 746119676, 659458703, 590895078, 545324008, 565932053, 555642450, 673550281, 543507614, 492008661, 527062965, 504391750, 720637753, 847267669, 491479637, 597065539, 515018415, 514327211, 773710557, 747184892, 755704693, 784437365, 706613128, 455226196, 534064480, 460991318, 494219137, 570065090, 552069721, 546419900, 543094851]
theorem time_4 : baseTimes.length = 40 ∧ variant4.length = 40 ∧
    timeMargin baseTimes.sum variant4.sum = -15046641378 := by decide
theorem saved_4 : (404 : Int) * baseTimes.sum ≤ 10000*(baseTimes.sum-variant4.sum) ∧
    10000*(baseTimes.sum-variant4.sum) < (405 : Int) * baseTimes.sum := by decide
#print axioms time_4
#print axioms saved_4
theorem stop (b : Bounds) : promote false 2 32 64 16 b = false := by rfl
#print axioms stop

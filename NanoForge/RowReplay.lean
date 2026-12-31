import NanoForge.Training

namespace NanoForge

/-- One globally scheduled AdamW transition for a single row coordinate. -/
structure AdamStep (R : Type) where
  lr : R
  wd : R
  beta1 : R
  beta2 : R
  eps : R
  grad : R

variable {R : Type}

def rowStep (o : Ops R) (s : AdamStep R) (a : Adam R) : Adam R :=
  adamW o s.lr s.wd s.beta1 s.beta2 s.eps a s.grad

def denseRowRun (o : Ops R) (steps : List (AdamStep R)) (a : Adam R) : Adam R :=
  steps.foldl (fun state step => rowStep o step state) a

theorem denseRowRun_append (o : Ops R) (xs ys : List (AdamStep R)) (a : Adam R) :
    denseRowRun o (xs ++ ys) a = denseRowRun o ys (denseRowRun o xs a) := by
  simp [denseRowRun, List.foldl_append]

theorem denseRowRun_clock (o : Ops R) (steps : List (AdamStep R)) (a : Adam R) :
    (denseRowRun o steps a).clock = a.clock + steps.length := by
  induction steps generalizing a with
  | nil => simp [denseRowRun]
  | cons step rest ih =>
      change (denseRowRun o rest (rowStep o step a)).clock = _
      rw [ih]
      simp [rowStep, adamW, List.length_cons, Nat.add_assoc]
      omega

/-- Lazy storage retains the base state and every missed scheduled transition.
Schedules are recorded per global step because they may vary. -/
structure LazyRow (R : Type) where
  base : Adam R
  pending : List (AdamStep R)

def defer (r : LazyRow R) (step : AdamStep R) : LazyRow R :=
  ⟨r.base, r.pending ++ [step]⟩

def rowMaterialize (o : Ops R) (r : LazyRow R) : Adam R :=
  denseRowRun o r.pending r.base

def reactivate (o : Ops R) (r : LazyRow R) (step : AdamStep R) : Adam R :=
  rowStep o step (rowMaterialize o r)

theorem rowMaterialize_initial (o : Ops R) (a : Adam R) :
    rowMaterialize o ⟨a, []⟩ = a := rfl

theorem rowMaterialize_after_defer (o : Ops R) (r : LazyRow R) (step : AdamStep R) :
    rowMaterialize o (defer r step) = rowStep o step (rowMaterialize o r) := by
  simp [rowMaterialize, defer, denseRowRun, List.foldl_append, rowStep]

theorem rowMaterialize_trace (o : Ops R) (a : Adam R) (steps : List (AdamStep R)) :
    rowMaterialize o ⟨a, steps⟩ = denseRowRun o steps a := rfl

theorem reactivate_matches_dense (o : Ops R) (a : Adam R)
    (idle pending : List (AdamStep R)) (step : AdamStep R) :
    reactivate o ⟨denseRowRun o idle a, pending⟩ step =
      denseRowRun o (idle ++ pending ++ [step]) a := by
  simp [reactivate, rowMaterialize, denseRowRun, List.foldl_append, rowStep]

/-- A zero gradient still enters the moment recurrences. -/
theorem idle_first_moment (o : Ops R) (a : Adam R)
    (lr wd beta1 beta2 eps : R) :
    (adamW o lr wd beta1 beta2 eps a (o.nat 0)).m =
      o.add (o.mul beta1 a.m) (o.mul (o.sub (o.nat 1) beta1) (o.nat 0)) := rfl

theorem idle_second_moment (o : Ops R) (a : Adam R)
    (lr wd beta1 beta2 eps : R) :
    (adamW o lr wd beta1 beta2 eps a (o.nat 0)).v =
      o.add (o.mul beta2 a.v)
        (o.mul (o.sub (o.nat 1) beta2) (o.mul (o.nat 0) (o.nat 0))) := rfl

/-- The weight coordinate includes decoupled decay on a zero-gradient step. -/
theorem idle_weight_decay (o : Ops R) (a : Adam R)
    (lr wd beta1 beta2 eps : R) :
    (adamW o lr wd beta1 beta2 eps a (o.nat 0)).weight =
      let m := o.add (o.mul beta1 a.m)
        (o.mul (o.sub (o.nat 1) beta1) (o.nat 0))
      let v := o.add (o.mul beta2 a.v)
        (o.mul (o.sub (o.nat 1) beta2) (o.mul (o.nat 0) (o.nat 0)))
      let c1 := o.sub (o.nat 1) (power o beta1 (a.clock + 1))
      let c2 := o.sub (o.nat 1) (power o beta2 (a.clock + 1))
      let den := o.add (o.sqrt (o.div v c2)) eps
      o.sub (o.mul a.weight (o.sub (o.nat 1) (o.mul lr wd)))
        (o.mul (o.div lr c1) (o.div m den)) := by
  rfl

end NanoForge

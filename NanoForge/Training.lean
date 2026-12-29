import NanoForge.Model
namespace NanoForge
variable {R : Type} {s : Shape}

/-- A packed position. None represents ignore_index, distinct from zero bytes. -/
structure Example (s : Shape) where
  ids : Stream (Token s)
  pos : Nat
  target : Option (Token s)

def next (ids : Stream (Token s)) (t : Nat) : Example s := ⟨ids,t,some (ids (t+1))⟩

def scoreWith (a : Kit R) (predict : Stream (Token s) → Stream (Vec R s.vocab)) (xs : List (Example s)) :=
  xs.filterMap fun e => e.target.map fun y => (y, a.ce (predict e.ids e.pos) y)

def losses (o : Ops R) (a : Kit R) (p : Model R s) (xs : List (Example s)) :=
  scoreWith a (logits o a p) xs

def meanOf (o : Ops R) (ys : List (Token s × R)) : Option R :=
  if ys.isEmpty then none else
    some (o.div (ys.foldr (fun r z => o.add r.2 z) (o.nat 0)) (o.nat ys.length))

def meanLoss (o : Ops R) (a : Kit R) (p : Model R s) (xs : List (Example s)) :=
  meanOf o (losses o a p xs)

def bytesOf (o : Ops R) (bytes : Token s → Nat) (ls : List (Token s × R)) : Option R :=
  let ys := ls.filter (fun r => bytes r.1 > 0)
  let n := (ys.map (fun r => bytes r.1)).sum
  if n = 0 then none else
    some (o.div (ys.foldr (fun r z => o.add r.2 z) (o.nat 0))
      (o.mul (o.log (o.nat 2)) (o.nat n)))

def bpb (o : Ops R) (a : Kit R) (p : Model R s) (bytes : Token s → Nat) (xs : List (Example s)) :=
  bytesOf o bytes (losses o a p xs)

theorem ignored (o : Ops R) (a : Kit R) (p : Model R s) (xs : List (Example s))
    (ids : Stream (Token s)) (t : Nat) :
    losses o a p (⟨ids,t,none⟩ :: xs) = losses o a p xs := by rfl

/-- Forward-mode directional semantics. Derivative rules are definitions.
    The scalar interpretation, parameter seeds and smoothness are separate obligations. -/
abbrev Dual (R : Type) := R × R
def dual (o : Ops R) (positive : R → Bool) : Ops (Dual R) where
  nat := fun n => (o.nat n, o.nat 0)
  eps := (o.eps, o.nat 0)
  add := fun a b => (o.add a.1 b.1, o.add a.2 b.2)
  sub := fun a b => (o.sub a.1 b.1, o.sub a.2 b.2)
  mul := fun a b => (o.mul a.1 b.1, o.add (o.mul a.2 b.1) (o.mul a.1 b.2))
  div := fun a b =>
    let q := o.div a.1 b.1
    (q, o.div (o.sub a.2 (o.mul q b.2)) b.1)
  sqrt := fun a =>
    let y := o.sqrt a.1
    (y, o.div a.2 (o.mul (o.nat 2) y))
  exp := fun a => (o.exp a.1, o.mul (o.exp a.1) a.2)
  log := fun a => (o.log a.1, o.div a.2 a.1)
  sigmoid := fun a =>
    let y := o.sigmoid a.1
    (y, o.mul (o.mul y (o.sub (o.nat 1) y)) a.2)
  tanh := fun a =>
    let y := o.tanh a.1
    (y, o.mul (o.sub (o.nat 1) (o.mul y y)) a.2)
  relu := fun a => (o.relu a.1, if positive a.1 then a.2 else o.nat 0)

structure Adam (R : Type) where
  weight : R
  m : R
  v : R
  clock : Nat

def power (o : Ops R) (x : R) (n : Nat) :=
  (List.replicate n x).foldl o.mul (o.nat 1)
def adamW (o : Ops R) (lr wd β₁ β₂ eps : R) (a : Adam R) (g : R) : Adam R :=
  let blend := fun b x y => o.add (o.mul b x) (o.mul (o.sub (o.nat 1) b) y)
  let m := blend β₁ a.m g
  let v := blend β₂ a.v (o.mul g g)
  let corr := fun b => o.sub (o.nat 1) (power o b (a.clock+1))
  let den := o.add (o.sqrt (o.div v (corr β₂))) eps
  let w := o.mul a.weight (o.sub (o.nat 1) (o.mul lr wd))
  ⟨o.sub w (o.mul (o.div lr (corr β₁)) (o.div m den)),m,v,a.clock+1⟩

theorem dense_clock (o : Ops R) (lr wd b c eps : R) (a : Adam R) :
    (adamW o lr wd b c eps a (o.nat 0)).clock = a.clock + 1 := rfl

/-- One seed per requested parameter direction. Update receives their loss tangents.
    U must include optimizer state, schedule, and any stochastic state. -/
structure Trainer (R U I : Type) (s : Shape) where
  seed : U → I → Model (Dual R) s
  update : U → (I → Option R) → U

variable {U I : Type}
def advance (o : Ops (Dual R)) (a : Kit (Dual R)) (tr : Trainer R U I s)
    (u : U) (batch : List (Example s)) :=
  tr.update u fun i => (meanLoss o a (tr.seed u i) batch).map Prod.snd

theorem trajectory (f g : U → I → U) (bs : List I) (u : U)
    (h : ∀ x b, f x b = g x b) : bs.foldl f u = bs.foldl g u := by
  induction bs generalizing u with
  | nil => rfl
  | cons b bs ih => simp only [List.foldl_cons, h, ih]

theorem streaming_training (o : Ops R) (pos : R → Bool) (tr : Trainer R U I s)
    (bs : List (List (Example s))) (u : U) :
    let d := dual o pos
    bs.foldl (advance d (candidate d) tr) u = bs.foldl (advance d (dense d) tr) u := by
  dsimp only
  rw [candidate_eq]

theorem streaming_eval (o : Ops R) (p : Model R s) (bytes : Token s → Nat)
    (xs : List (Example s)) :
    bpb o (candidate o) p bytes xs = bpb o (dense o) p bytes xs := by rw [candidate_eq]
end NanoForge

import Std
namespace NanoForge

/-- Each primitive has a fixed meaning for both runs. No arithmetic laws assumed. -/
structure Ops (R : Type) where
  nat : Nat → R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  div : R → R → R
  sqrt : R → R
  exp : R → R
  log : R → R
  sigmoid : R → R
  tanh : R → R
  relu : R → R
  eps : R

abbrev Vec (R : Type) (n : Nat) := Fin n → R
abbrev Mat (R : Type) (m n : Nat) := Fin m → Vec R n
abbrev Item (R : Type) (n : Nat) := R × Vec R n

variable {R : Type} {m n : Nat}

def zip (f : R → R → R) (a b : Vec R n) : Vec R n := fun i => f (a i) (b i)
def scale (o : Ops R) (r : R) (a : Vec R n) : Vec R n := fun i => o.mul r (a i)
def dot (o : Ops R) (a b : Vec R n) : R :=
  (List.finRange n).foldr (fun i s => o.add (o.mul (a i) (b i)) s) (o.nat 0)
def linear (o : Ops R) (w : Mat R m n) (x : Vec R n) : Vec R m :=
  fun i => dot o (w i) x
def rms (o : Ops R) (x : Vec R n) : Vec R n :=
  let d := o.sqrt (o.add (o.div (dot o x x) (o.nat n)) o.eps)
  fun i => o.div (x i) d

/-- Split-half RoPE. The caller supplies the trigonometric table. -/
def rope (o : Ops R) (c s : Vec R n) (x : Vec R (2*n)) : Vec R (2*n) :=
  fun i =>
    let j : Fin n := if h : i.val < n then ⟨i.val,h⟩ else ⟨i.val-n,by omega⟩
    let a := x ⟨j.val,by omega⟩
    let b := x ⟨j.val+n,by omega⟩
    if i.val < n then o.add (o.mul a (c j)) (o.mul b (s j))
    else o.sub (o.mul b (c j)) (o.mul a (s j))

def denom (o : Ops R) (xs : List (Item R n)) :=
  xs.foldr (fun p z => o.add p.1 z) (o.nat 0)
def numerator (o : Ops R) (xs : List (Item R n)) :=
  xs.foldr (fun p z => zip o.add (scale o p.1 p.2) z) (fun _ => o.nat 0)
def reference (o : Ops R) (xs : List (Item R n)) : Vec R n :=
  fun i => o.div (numerator o xs i) (denom o xs)

def accumulate (o : Ops R) (p z : Item R n) : Item R n :=
  (o.add p.1 z.1, zip o.add (scale o p.1 p.2) z.2)
def fused (o : Ops R) (xs : List (Item R n)) : Item R n :=
  xs.foldr (accumulate o) (o.nat 0, fun _ => o.nat 0)

theorem fused_spec (o : Ops R) (xs : List (Item R n)) :
    fused o xs = (denom o xs, numerator o xs) := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    change accumulate o a (fused o xs) = _
    rw [ih]
    rfl

def tiled (o : Ops R) (chunks : List (List (Item R n))) : Item R n :=
  chunks.foldr (fun block z => block.foldr (accumulate o) z) (o.nat 0, fun _ => o.nat 0)

/-- Carry the accumulator across tiles, without reassociation. -/
theorem tiled_spec (o : Ops R) (chunks : List (List (Item R n))) :
    tiled o chunks = fused o chunks.flatten := by
  induction chunks with
  | nil => rfl
  | cons block rest ih =>
    change block.foldr (accumulate o) (tiled o rest) = _
    rw [ih]
    simp [fused, List.foldr_append]

def streaming (o : Ops R) (xs : List (Item R n)) : Vec R n :=
  let z := tiled o [xs.take (xs.length / 2), xs.drop (xs.length / 2)]
  fun i => o.div (z.2 i) z.1

theorem streaming_spec (o : Ops R) (xs : List (Item R n)) :
    streaming o xs = reference o xs := by
  simp [streaming, tiled_spec, fused_spec, reference]
  rfl

/-- Replace a kernel once, for every shape used by its clients. -/
structure Kit (R : Type) where
  project : ∀ {a b}, Mat R a b → Vec R b → Vec R a
  normalize : ∀ {a}, Vec R a → Vec R a
  rotate : ∀ {a}, Vec R a → Vec R a → Vec R (2*a) → Vec R (2*a)
  reduce : ∀ {a}, List (Item R a) → Vec R a
  activate : R → R
  cap : R → R
  ce : ∀ {a}, Vec R a → Fin a → R

def dense (o : Ops R) : Kit R where
  project := linear o
  normalize := rms o
  rotate := rope o
  reduce := reference o
  activate := fun x => o.mul (o.relu x) (o.relu x)
  cap := fun x => o.mul (o.nat 15) (o.tanh (o.div x (o.nat 15)))
  ce := fun {a} x y =>
    let z := (List.finRange a).foldr (fun j s => o.add (o.exp (x j)) s) (o.nat 0)
    o.sub (o.log z) (x y)

def candidate (o : Ops R) : Kit R := {dense o with reduce := streaming o}

theorem candidate_eq (o : Ops R) : candidate o = dense o := by
  have h : (fun {a} => @streaming R a o) = (fun {a} => @reference R a o) := by
    funext n xs
    exact streaming_spec o xs
  unfold candidate
  rw [h]
  rfl

end NanoForge

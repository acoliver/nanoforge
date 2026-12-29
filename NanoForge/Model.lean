import NanoForge.Kernels
namespace NanoForge

structure Shape where
  vocab : Nat
  layers : Nat
  kv : Nat
  groupSize : Nat
  halfDim : Nat
  depth : 0 < layers
  positive : 0 < kv ∧ 0 < groupSize ∧ 0 < halfDim
  channels : 24 ≤ kv * groupSize * (2 * halfDim)

def Shape.dim (s : Shape) := 2 * s.halfDim
def Shape.heads (s : Shape) := s.kv * s.groupSize
def Shape.width (s : Shape) := s.heads * s.dim
abbrev Token (s : Shape) := Fin s.vocab
abbrev Stream (A : Type) := Nat → A
abbrev Row (R : Type) (s : Shape) := Vec R s.width

structure Block (R : Type) (s : Shape) where
  q : Fin s.heads → Mat R s.dim s.width
  k : Fin s.kv → Mat R s.dim s.width
  v : Fin s.kv → Mat R s.dim s.width
  ve : Token s → Fin s.kv → Vec R s.dim
  gate : Mat R s.kv 12
  out : Mat R s.width s.width
  up : Mat R (4*s.width) s.width
  down : Mat R s.width (4*s.width)
  resid : R
  initial : R

structure Model (R : Type) (s : Shape) where
  embed : Token s → Row R s
  smearGate : Vec R 24
  smear : R
  layer : Nat → Block R s
  left : Nat → Nat
  cos : Stream (Vec R s.halfDim)
  sin : Stream (Vec R s.halfDim)
  backout : R
  head : Mat R s.vocab s.width

variable {R : Type} {s : Shape}
def window (len layers i : Nat) (short : Bool) :=
  if i + 1 = layers ∨ !short then len else ((len + 511) / 512) * 128

def keys (t left : Nat) := (List.range (t+1)).filter (fun j => t - j ≤ left)
theorem key_range {t left j : Nat} :
    j ∈ keys t left ↔ j ≤ t ∧ t - j ≤ left := by
  simp [keys, Nat.lt_succ_iff]

def first {n : Nat} (x : Row R s) (h : n ≤ 24) : Vec R n :=
  fun i => x ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_trans h s.channels)⟩

def input (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) (t : Nat) :=
  let x := a.normalize (p.embed (ids t))
  if t = 0 then x else
    let g := o.mul p.smear (o.sigmoid (dot o p.smearGate (first x (by decide))))
    zip o.add x (scale o g (a.normalize (p.embed (ids (t-1)))))

def group (s : Shape) (h : Fin s.heads) : Fin s.kv :=
  ⟨h.val / s.groupSize, (Nat.div_lt_iff_lt_mul s.positive.2.1).mpr h.isLt⟩

def joinHeads (y : Fin s.heads → Vec R s.dim) : Row R s :=
  have hd : 0 < s.dim := Nat.mul_pos (by decide) s.positive.2.2
  fun i => y ⟨i.val / s.dim, (Nat.div_lt_iff_lt_mul hd).mpr i.isLt⟩
    ⟨i.val % s.dim, Nat.mod_lt _ hd⟩

def qk (o : Ops R) (a : Kit R) (p : Model R s) (j : Nat) (x : Vec R s.dim) :=
  scale o (o.div (o.nat 6) (o.nat 5)) (a.normalize (a.rotate (p.cos j) (p.sin j) x))

def value (o : Ops R) (a : Kit R) (b : Block R s) (i : Nat) (id : Token s)
    (g : Fin s.kv) (x : Row R s) :=
  let v := a.project (b.v g) x
  if i % 2 = (s.layers-1) % 2 then
    let gate := o.mul (o.nat 3) (o.sigmoid (dot o (b.gate g) (first x (by decide))))
    zip o.add v (scale o gate (b.ve id g))
  else v

def attend (o : Ops R) (a : Kit R) (p : Model R s) (i : Nat)
    (ids : Stream (Token s)) (x : Stream (Row R s)) (t : Nat) (h : Fin s.heads) :=
  let b := p.layer i
  let g := group s h
  let q := qk o a p t (a.project (b.q h) (x t))
  a.reduce ((keys t (p.left i)).map fun j =>
    let k := qk o a p j (a.project (b.k g) (x j))
    let score := o.div (dot o q k) (o.sqrt (o.nat s.dim))
    (o.exp score, value o a b i (ids j) g (x j)))

def mlp (a : Kit R) (b : Block R s) (x : Row R s) :=
  a.project b.down (a.activate ∘ a.project b.up x)

def block (o : Ops R) (a : Kit R) (p : Model R s) (i : Nat)
    (ids : Stream (Token s)) (x : Stream (Row R s)) (t : Nat) : Row R s :=
  let b := p.layer i
  let y := joinHeads (s := s) (attend o a p i ids (fun j => a.normalize (x j)) t)
  let u := zip o.add (x t) (a.project b.out y)
  zip o.add u (mlp a b (a.normalize u))

/-- State retains both current row and captured midpoint. -/
abbrev State (R : Type) (s : Shape) := Row R s × Row R s
abbrev Step (R : Type) (s : Shape) :=
  Nat → Stream (Token s) → Stream (State R s) → Stream (State R s)

def step (o : Ops R) (a : Kit R) (p : Model R s) : Step R s := fun i ids st t =>
  let b := p.layer i
  let mixed := fun j => zip o.add (scale o b.resid (st j).1)
    (scale o b.initial (input o a p ids j))
  let y := block o a p i ids mixed t
  (y, if i = s.layers / 2 then y else (st t).2)

def run (init : Stream (State R s)) (f : Step R s) (ids : Stream (Token s)) :
    Nat → Stream (State R s)
  | 0 => init
  | i+1 => f i ids (run init f ids i)

def start (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) :
    Stream (State R s) := fun t => (input o a p ids t, fun _ => o.nat 0)

def finish (o : Ops R) (a : Kit R) (p : Model R s) (st : State R s) : Vec R s.vocab :=
  let x := a.normalize (zip o.sub st.1 (scale o p.backout st.2))
  a.cap ∘ a.project p.head x

def logits (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) (t : Nat) :=
  finish o a p (run (start o a p ids) (step o a p) ids s.layers t)

/-- Contextual replacement. Agreement is needed only on reachable reference states. -/
theorem replace_steps (init : Stream (State R s)) (f g : Step R s) (ids : Stream (Token s))
    (h : ∀ i, i < s.layers → ∀ t, g i ids (run init f ids i) t = run init f ids (i+1) t)
    (n : Nat) (hn : n ≤ s.layers) : run init g ids n = run init f ids n := by
  induction n with
  | zero => rfl
  | succ i ih =>
    rw [run, ih (by omega)]
    exact funext (h i hn)

end NanoForge

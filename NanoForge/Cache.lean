import NanoForge.Training
namespace NanoForge
variable {R : Type} {s : Shape} {A : Type} {n : Nat}

/-- Boxed so the Lean compiler cannot move tabulation under a per-index lambda. -/
structure Table (A : Type) where
  read : A

@[noinline] def freeze (x : Vec A n) : Table (Vec A n) :=
  let ys := Array.ofFn x
  ⟨fun i => ys[i.val]'(by simp [ys])⟩

theorem freeze_eq (x : Vec A n) : (freeze x).read = x := by
  funext i
  simp [freeze]

@[noinline] def save (n : Nat) (x : Stream A) : Table (Stream A) :=
  let ys := freeze (n := n) (fun i => x i.val)
  ⟨fun i => if h : i < n then ys.read ⟨i,h⟩ else x i⟩

theorem save_eq (n : Nat) (x : Stream A) : (save n x).read = x := by
  funext i
  simp [save, freeze_eq]

def eagerHead (o : Ops R) (a : Kit R) (p : Model R s) (i : Nat)
    (ids : Stream (Token s)) (x : Stream (Row R s)) (t : Nat) (h : Fin s.heads) :=
  let b := p.layer i
  let g := group s h
  let q := freeze (qk o a p t (freeze (a.project (b.q h) (x t))).read)
  let xs := (keys t (p.left i)).map fun j =>
    let k := freeze (qk o a p j (freeze (a.project (b.k g) (x j))).read)
    let score := o.div (dot o q.read k.read) (o.sqrt (o.nat s.dim))
    (o.exp score, value o a b i (ids j) g (x j))
  freeze (a.reduce xs)

theorem eagerHead_eq (o : Ops R) (a : Kit R) (p : Model R s) (i : Nat)
    (ids : Stream (Token s)) (x : Stream (Row R s)) (t : Nat) (h : Fin s.heads) :
    (eagerHead o a p i ids x t h).read = attend o a p i ids x t h := by
  simp only [eagerHead, freeze_eq]
  rfl

def eagerInput (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) (t : Nat) :=
  let x := freeze (a.normalize (p.embed (ids t)))
  if t = 0 then x else
    let g := o.mul p.smear (o.sigmoid (dot o p.smearGate (first x.read (by decide))))
    freeze (zip o.add x.read (scale o g (a.normalize (p.embed (ids (t-1))))))

theorem eagerInput_eq (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) (t : Nat) :
    (eagerInput o a p ids t).read = input o a p ids t := by
  unfold eagerInput input
  split <;> simp [freeze_eq]

@[noinline] def evalRows (o : Ops R) (a : Kit R) (p : Model R s) (n i : Nat)
    (ids : Stream (Token s)) (st : Stream (State R s))
    (mixed x : Table (Stream (Table (Row R s)))) :=
  let b := p.layer i
  save n fun t =>
    let heads := freeze (eagerHead o a p i ids (fun j => (x.read j).read) t)
    let y := freeze (joinHeads (s := s) (fun h => (heads.read h).read))
    let u := freeze (zip o.add (mixed.read t).read (a.project b.out y.read))
    let v := freeze (a.normalize u.read)
    let z := freeze (a.activate ∘ a.project b.up v.read)
    let r := freeze (zip o.add u.read (a.project b.down z.read))
    (r.read, if i = s.layers / 2 then r.read else (st t).2)

def eager (o : Ops R) (a : Kit R) (p : Model R s) (n i : Nat)
    (ids : Stream (Token s)) (st : Stream (State R s)) : Table (Stream (State R s)) :=
  let b := p.layer i
  let mixed := save n fun j => freeze (zip o.add (scale o b.resid (st j).1)
    (scale o b.initial (eagerInput o a p ids j).read))
  let x := save n fun j => freeze (a.normalize (mixed.read j).read)
  evalRows o a p n i ids st mixed x

theorem eager_eq (o : Ops R) (a : Kit R) (p : Model R s) (n i : Nat)
    (ids : Stream (Token s)) (st : Stream (State R s)) :
    (eager o a p n i ids st).read = step o a p i ids st := by
  unfold eager evalRows
  simp only [save_eq, freeze_eq, eagerHead_eq, eagerInput_eq]
  rfl

def tabRun (o : Ops R) (a : Kit R) (p : Model R s) (n : Nat)
    (ids : Stream (Token s)) : Nat → Table (Stream (State R s))
  | 0 => save n (fun t => ((eagerInput o a p ids t).read, fun _ => o.nat 0))
  | i+1 => eager o a p n i ids (tabRun o a p n ids i).read

theorem tabRun_eq (o : Ops R) (a : Kit R) (p : Model R s) (n : Nat)
    (ids : Stream (Token s)) (i : Nat) :
    (tabRun o a p n ids i).read = run (start o a p ids) (step o a p) ids i := by
  induction i with
  | zero => simp only [tabRun, save_eq, eagerInput_eq, run, start] <;> rfl
  | succ j ih => rw [tabRun, eager_eq, ih, run]

@[noinline] def outputRows (n : Nat) (o : Ops R) (a : Kit R) (p : Model R s)
    (states : Table (Stream (State R s))) :=
  let ys := save n fun t =>
    let st := states.read t
    let x := freeze (a.normalize (zip o.sub st.1 (scale o p.backout st.2)))
    freeze (a.cap ∘ a.project p.head x.read)
  ys

def materialize (n : Nat) (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) :=
  outputRows n o a p (tabRun o a p n ids s.layers)

def cached (n : Nat) (o : Ops R) (a : Kit R) (p : Model R s) (ids : Stream (Token s)) :=
  fun i => ((materialize n o a p ids).read i).read

theorem cached_eq (n : Nat) (o : Ops R) (a : Kit R) (p : Model R s)
    (ids : Stream (Token s)) : cached n o a p ids = logits o a p ids := by
  funext j
  simp only [cached, materialize, outputRows, save_eq, freeze_eq, tabRun_eq]
  rfl

theorem cached_loss (n : Nat) (o : Ops R) (a : Kit R) (p : Model R s)
    (xs : List (Example s)) :
    scoreWith a (cached n o a p) xs = losses o a p xs := by
  rw [show cached n o a p = logits o a p from funext (cached_eq n o a p)]
  rfl
end NanoForge

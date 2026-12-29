import NanoForge
open NanoForge

def fp : Ops Float where
  nat := Float.ofNat
  add := (· + ·)
  sub := (· - ·)
  mul := (· * ·)
  div := (· / ·)
  sqrt := Float.sqrt
  exp := Float.exp
  log := Float.log
  sigmoid := fun x => 1 / (1 + Float.exp (-x))
  tanh := Float.tanh
  relu := fun x => if x > 0 then x else 0
  eps := 1 / 8388608

abbrev D := Dual Float
def d := dual fp (fun x => x > 0)
def cfg : Shape := ⟨7, 3, 1, 2, 6, by decide, by decide, by decide⟩

def w (tag i : Nat) : D :=
  let k := i + tag * 113
  ((Float.ofNat ((k*k + 31*k + 17) % 101) - 50) / 512,
   (Float.ofNat ((k*k + 13*k + 5) % 97) - 48) / 1024)
def mat {m n : Nat} (tag : Nat) : Mat D m n :=
  fun i j => w tag (i.val * n + j.val)
def shifted (tag i : Nat) (x : Float) : D := ((w tag i).1 + x, (w tag i).2)
def angle (t j : Nat) : Float := Float.ofNat t / (100000 ^ (Float.ofNat j / 6))

def fixture : Model D cfg where
  embed := mat 1
  smearGate := fun j => w 2 j.val
  smear := shifted 3 0 0.3
  backout := shifted 4 0 0.2
  head := mat 5
  cos := fun i j => (Float.cos (angle i j.val), 0)
  sin := fun i j => (Float.sin (angle i j.val), 0)
  left := fun i => if i == 0 then 1 else 4
  layer := fun i =>
    let t := 10 * (i+1)
    { q := fun h j l => w t ((h.val*12+j.val)*24 + l.val)
      k := fun _ => mat (t+1)
      v := fun _ => mat (t+2)
      ve := fun id _ j => w (t+3) (id.val*12+j.val)
      gate := mat (t+4)
      out := mat (t+5)
      up := mat (t+6)
      down := mat (t+7)
      resid := shifted 6 i 1.1
      initial := shifted 7 i 0.15 }

def ids : Stream (Token cfg) := fun i => ⟨(3*i+1)%7, Nat.mod_lt _ (by decide)⟩
def batch : List (Example cfg) :=
  [next ids 0, ⟨ids,1,none⟩, next ids 2, next ids 3]

def main : IO Unit := do
  let a := candidate d
  let z := materialize 4 d a fixture ids
  for i in [:4] do
    let y := (z.read i).read
    for j in List.finRange cfg.vocab do
      IO.println s!"{(y j).1} {(y j).2}"
  let ls := scoreWith a (s := cfg) (fun _ i => (z.read i).read) batch
  let some loss := meanOf d ls | throw (IO.userError "empty")
  let some score := bytesOf d (fun i => i.val % 3) ls | throw (IO.userError "empty")
  IO.println s!"{loss.1} {loss.2}"
  IO.println s!"{score.1} {score.2}"

import NanoForge.Training
namespace NanoForge
variable {R : Type} {n : Nat}

/-- Preserve the whole ordered support, including the tail tile. -/
def tiledCE (o : Ops R) (tiles : List (List (Fin n))) (x : Vec R n) (y : Fin n) :=
  let add := fun j z => o.add (o.exp (x j)) z
  let z := tiles.foldr (fun tile acc => tile.foldr add acc) (o.nat 0)
  o.sub (o.log z) (x y)

theorem fold_tiles {A : Type} (f : A → R → R) (z : R) (tiles : List (List A)) :
    tiles.foldr (fun tile acc => tile.foldr f acc) z = tiles.flatten.foldr f z := by
  induction tiles with
  | nil => rfl
  | cons tile tiles ih => simp only [List.foldr_cons, ih, List.flatten_cons, List.foldr_append]

theorem tiledCE_spec (o : Ops R) (tiles : List (List (Fin n)))
    (full : tiles.flatten = List.finRange n) (x : Vec R n) (y : Fin n) :
    tiledCE o tiles x y = (dense o).ce x y := by
  unfold tiledCE
  dsimp only
  rw [fold_tiles, full]
  rfl

structure Layout where
  tiles : ∀ n, List (List (Fin n))
  full : ∀ n, (tiles n).flatten = List.finRange n

def splitAtRow (cut : Nat) : Layout where
  tiles := fun n => [(List.finRange n).take cut, (List.finRange n).drop cut]
  full := by intro n; simp

def tiledKit (o : Ops R) (l : Layout) : Kit R :=
  {dense o with ce := fun {n} => tiledCE o (l.tiles n)}

theorem tiledKit_eq (o : Ops R) (l : Layout) : tiledKit o l = dense o := by
  have h : (fun {n} => tiledCE o (l.tiles n)) = @Kit.ce R (dense o) := by
    funext n x y
    exact tiledCE_spec o _ (l.full n) x y
  unfold tiledKit
  rw [h]

theorem tiled_training {s : Shape} {U I : Type} (l : Layout) (o : Ops R)
    (pos : R → Bool) (tr : Trainer R U I s) (bs : List (List (Example s))) (u : U) :
    let d := dual o pos
    bs.foldl (advance d (tiledKit d l) tr) u = bs.foldl (advance d (dense d) tr) u := by
  dsimp only
  rw [tiledKit_eq]

/-- If the untouched portion already consumes the deadline, any positive
    extra work rules out the target. Times are integer ticks for the same workload. -/
theorem no_budget (base untouched overhead work target : Nat)
    (bound : base * (100-target) ≤ 100 * untouched) (cost : 0 < overhead + work) :
    base * (100-target) < 100 * (untouched + overhead + work) := by omega

end NanoForge

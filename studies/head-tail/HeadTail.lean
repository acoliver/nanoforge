namespace HeadTail

variable {R : Type}

structure Ops where
  add : R → R → R
  exp : R → R
  zero : R
  log : R → R
  sub : R → R → R

def classes := List.finRange 257

def tiles := [classes.take 64, classes.drop 64]

def addTerm (o : Ops) (x : Fin 257 → R) (j : Fin 257) (acc : R) :=
  o.add (o.exp (x j)) acc

def denseCE (o : Ops) (x : Fin 257 → R) (y : Fin 257) :=
  let z := classes.foldr (addTerm o x) o.zero
  o.sub (o.log z) (x y)

def tiledCE (o : Ops) (x : Fin 257 → R) (y : Fin 257) :=
  let z := tiles.foldr (fun tile acc => tile.foldr (addTerm o x) acc) o.zero
  o.sub (o.log z) (x y)

theorem fold_tiles {A : Type} (f : A → R → R) (z : R) (parts : List (List A)) :
    parts.foldr (fun part acc => part.foldr f acc) z = parts.flatten.foldr f z := by
  induction parts with
  | nil => rfl
  | cons part parts ih => simp only [List.foldr_cons, ih, List.flatten_cons, List.foldr_append]

theorem tailTiles_cover_all : tiles.flatten = classes := by
  simp [tiles, classes]

theorem tailSplitCE_eq_dense (o : Ops) (x : Fin 257 → R) (y : Fin 257) :
    tiledCE o x y = denseCE o x y := by
  change o.sub (o.log (tiles.foldr (fun tile acc => tile.foldr (addTerm o x) acc) o.zero)) (x y) =
    o.sub (o.log (classes.foldr (addTerm o x) o.zero)) (x y)
  rw [fold_tiles, tailTiles_cover_all]

end HeadTail

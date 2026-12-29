import NanoForge.Model
namespace NanoForge
variable {R : Type} {s : Shape} {A : Type}
def Agree (x y : Stream A) (t : Nat) := ∀ j, j ≤ t → x j = y j

theorem input_local (o : Ops R) (a : Kit R) (p : Model R s) {ids ids' : Stream (Token s)}
    {t : Nat} (h : Agree ids ids' t) : input o a p ids t = input o a p ids' t := by
  unfold input
  rw [h t (by omega), h (t-1) (by omega)]

theorem attend_local (o : Ops R) (a : Kit R) (p : Model R s) (i t : Nat)
    (ids ids' : Stream (Token s)) (x y : Stream (Row R s)) (h : Fin s.heads)
    (ht : x t = y t)
    (hk : ∀ j, j ∈ keys t (p.left i) → ids j = ids' j ∧ x j = y j) :
    attend o a p i ids x t h = attend o a p i ids' y t h := by
  unfold attend
  rw [ht]
  dsimp only
  apply congrArg a.reduce
  apply List.map_congr_left
  intro j hj
  rw [(hk j hj).1, (hk j hj).2]

theorem block_local (o : Ops R) (a : Kit R) (p : Model R s) (i t : Nat)
    {ids ids' : Stream (Token s)} {x y : Stream (Row R s)}
    (hi : Agree ids ids' t) (hx : Agree x y t) :
    block o a p i ids x t = block o a p i ids' y t := by
  have e : attend o a p i ids (fun j => a.normalize (x j)) t =
      attend o a p i ids' (fun j => a.normalize (y j)) t := by
    funext h
    apply attend_local
    · rw [hx t (by omega)]
    · intro j hj
      have le := (key_range.mp hj).1
      exact ⟨hi j le, congrArg a.normalize (hx j le)⟩
  unfold block
  rw [e, hx t (by omega)]

theorem run_local (o : Ops R) (a : Kit R) (p : Model R s)
    {ids ids' : Stream (Token s)} {t : Nat} (hi : Agree ids ids' t) (n : Nat) :
    Agree (run (start o a p ids) (step o a p) ids n)
      (run (start o a p ids') (step o a p) ids' n) t := by
  have inp : Agree (input o a p ids) (input o a p ids') t :=
    fun j hj => input_local o a p (fun k hk => hi k (by omega))
  induction n with
  | zero =>
    intro j hj
    simp only [run, start, inp j hj]
  | succ i ih =>
    intro j hj
    simp only [run, step]
    rw [ih j hj]
    have hb := @block_local R s o a p i j ids ids'
    congr 1
    · apply hb
      · exact fun k hk => hi k (by omega)
      · intro k hk
        dsimp only
        rw [ih k (by omega), inp k (by omega)]
    · split
      · apply hb
        · exact fun k hk => hi k (by omega)
        · intro k hk
          dsimp only
          rw [ih k (by omega), inp k (by omega)]
      · rfl

theorem causal (o : Ops R) (a : Kit R) (p : Model R s)
    {ids ids' : Stream (Token s)} {t : Nat} (hi : Agree ids ids' t) :
    logits o a p ids t = logits o a p ids' t :=
  congrArg (finish o a p) (run_local o a p hi s.layers t (Nat.le_refl t))
end NanoForge

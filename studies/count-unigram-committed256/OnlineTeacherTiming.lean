import Lean

namespace CountUnigramCommitted256

def onlineCount (history : List Nat) (time token : Nat) : Nat :=
  ((history.take time).filter (fun item => item == token)).length

theorem current_batch_is_not_in_its_teacher
    (history : List Nat) (current token : Nat) :
    onlineCount (history ++ [current]) history.length token =
      onlineCount history history.length token := by
  simp [onlineCount]

/-- At the stream boundary, the first target has no past count; the next target
    sees the first label only when it matches the queried continuation. -/
theorem first_label_boundary_witness (token other : Nat) :
    onlineCount [token] 0 token = 0 ∧
    onlineCount [token] 1 token = 1 ∧
    onlineCount [other] 1 token = if other == token then 1 else 0 := by
  constructor
  · simp [onlineCount]
  constructor
  · simp [onlineCount]
  · by_cases h : other = token <;> simp [onlineCount, h]

end CountUnigramCommitted256

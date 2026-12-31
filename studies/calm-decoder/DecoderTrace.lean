import Init

namespace CalmDecoderTrace

def shiftedTarget (tokens : List Nat) (position : Nat) : Option Nat :=
  tokens[position + 1]?

def generationRow (promptLength offset : Nat) : Nat :=
  promptLength + offset

def emittedAfterTruncation (already proposed limit : Nat) : Nat :=
  min proposed (limit - already)

theorem training_target_is_successor (tokens : List Nat) (position : Nat) :
    shiftedTarget tokens position = tokens[position + 1]? := by
  rfl

theorem generation_first_row_is_prefix_length (promptLength : Nat) :
    generationRow promptLength 0 = promptLength := by
  simp [generationRow]

theorem truncation_never_emits_more_than_proposed
    (already proposed limit : Nat) :
    emittedAfterTruncation already proposed limit ≤ proposed := by
  exact Nat.min_le_left _ _

end CalmDecoderTrace

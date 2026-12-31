import NanoForge.RowReplay

namespace RowReplayStudy
open NanoForge

/-- An integer interpretation for a concrete recurrence witness. The roots and
transcendentals are irrelevant to the zero-gradient trace and are set to zero. -/
def toyOps : Ops Int where
  nat := Int.ofNat
  add := Int.add
  sub := Int.sub
  mul := Int.mul
  div := fun a b => a / b
  sqrt := fun _ => 0
  exp := fun _ => 0
  log := fun _ => 0
  sigmoid := fun _ => 0
  tanh := fun _ => 0
  relu := fun a => max a 0
  eps := 1

def idleA : Adam Int := ⟨7, 2, 3, 0⟩
def firstSchedule : AdamStep Int := ⟨1, 0, 1, 1, 1, 0⟩
def decayingSchedule : AdamStep Int := ⟨1, 1, 1, 1, 1, 0⟩
def reactivateSchedule : AdamStep Int := ⟨2, 0, 1, 1, 1, 1⟩
def gap : List (AdamStep Int) := [firstSchedule, decayingSchedule]

def naiveClockSkip (a : Adam Int) (n : Nat) : Adam Int :=
  { a with clock := a.clock + n }

def replayedThenActive : Adam Int :=
  rowStep toyOps reactivateSchedule (denseRowRun toyOps gap idleA)

def naiveThenActive : Adam Int :=
  rowStep toyOps reactivateSchedule (naiveClockSkip idleA gap.length)

theorem m_step_clock_law :
    (denseRowRun toyOps gap idleA).clock = idleA.clock + 2 := by
  simpa [gap] using denseRowRun_clock toyOps gap idleA

theorem exact_lazy_materialization :
    rowMaterialize toyOps ⟨idleA, gap⟩ = denseRowRun toyOps gap idleA :=
  rowMaterialize_trace toyOps idleA gap

theorem reactivation_after_replay :
    reactivate toyOps ⟨idleA, gap⟩ reactivateSchedule = replayedThenActive := rfl

theorem naive_clock_skip_is_wrong : replayedThenActive.weight ≠ naiveThenActive.weight := by
  decide

theorem witness_includes_requested_conditions :
    idleA.m = 2 ∧ idleA.v = 3 ∧ firstSchedule.wd ≠ decayingSchedule.wd ∧
    decayingSchedule.wd ≠ 0 ∧ reactivateSchedule.grad ≠ 0 ∧ gap.length = 2 := by
  decide

#print axioms m_step_clock_law
#print axioms exact_lazy_materialization
#print axioms reactivation_after_replay
#print axioms naive_clock_skip_is_wrong
#print axioms witness_includes_requested_conditions
end RowReplayStudy

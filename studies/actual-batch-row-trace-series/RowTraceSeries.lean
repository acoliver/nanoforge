import NanoForge.RowReplay

namespace RowTraceSeries
open NanoForge

/-- Integer operations make the discrete replay witness executable. -/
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

def idleSchedule : AdamStep Int := ⟨1, 1, 1, 1, 1, 0⟩
def activeSchedule : AdamStep Int := ⟨1, 1, 1, 1, 1, 1⟩
def startState : Adam Int := ⟨7, 2, 3, 0⟩
def activeIdleActive : List (AdamStep Int) := [activeSchedule, idleSchedule, activeSchedule]

theorem active_idle_active_replay_is_dense :
    reactivate toyOps ⟨rowStep toyOps activeSchedule startState, [idleSchedule]⟩ activeSchedule =
      denseRowRun toyOps activeIdleActive startState := by
  exact reactivate_matches_dense toyOps startState [activeSchedule] [idleSchedule] activeSchedule

theorem three_batch_clock_is_three :
    (denseRowRun toyOps activeIdleActive startState).clock = 3 := by
  rw [denseRowRun_clock]
  rfl

#check active_idle_active_replay_is_dense
#print axioms active_idle_active_replay_is_dense
#print axioms three_batch_clock_is_three

end RowTraceSeries

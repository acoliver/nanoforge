import Lean

namespace NeighborFit

def rowMass (baseMass candidateMass weight : Int) : Int :=
  (1 - weight) * baseMass + weight * candidateMass

theorem convexMixturePreservesMass
    (baseMass candidateMass weight : Int)
    (hbase : baseMass = 1) (hcandidate : candidateMass = 1) :
    rowMass baseMass candidateMass weight = 1 := by
  rw [rowMass, hbase, hcandidate]
  omega

end NeighborFit

import NanoForge.Vocabulary

namespace HeadTail

variable {R : Type}

/-- Under Lean's abstract operations, the uneven-tail split computes the dense objective. -/
theorem tailSplitCE_eq_dense (o : NanoForge.Ops R) (x : NanoForge.Vec R 257)
    (y : Fin 257) :
    NanoForge.tiledCE o ((NanoForge.splitAtRow 64).tiles 257) x y = (NanoForge.dense o).ce x y := by
  exact NanoForge.tiledCE_spec o _ ((NanoForge.splitAtRow 64).full 257) x y

end HeadTail

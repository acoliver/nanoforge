import Lean
import NanoForge
open Lean
run_cmd do
  let env ← getEnv
  let mut count := 0
  for (name, info) in env.constants do
    let some idx := env.getModuleIdxFor? name | continue
    let mod := env.header.moduleNames[idx.toNat]!
    unless (`NanoForge).isPrefixOf mod do continue
    if !info.isTheorem then continue
    let deps ← collectAxioms name
    for ax in deps do
      unless #[`propext, `Classical.choice, `Quot.sound].contains ax do
        throwError "{name} depends on {ax}"
    count := count + 1
  if count == 0 then throwError "empty audit"
  logInfo m!"checked dependencies of {count} theorem declarations (including generated lemmas)"

# Neighbor-fit update-160 adapter

The update-160 child adapter was frozen and launched once through Forge. The launch verified all recorded SHA-256 fingerprints, read the two calibration groups and reserved heldout group, and loaded the existing update-160 checkpoint and prefix counts. It stopped on the first calibration token while converting a tensor that still required gradients to NumPy. No BPB or fitted-versus-control number was produced. Forge recorded the launch as failed, and the study is inconclusive rather than a forecast miss.

The frozen parent plan specified update 256, while the assignment explicitly required the existing update-160 checkpoint. The child records that change without modifying the parent. The adapter included dense, raw conditional-count, simplex-fit, ridge, similarity and shuffled controls; all conditional components were designed to have full vocabulary mass and used convex mixtures. The synthetic tests and Lean mass identity passed before the real-data launch. Those controls did not exercise the real scoring call's gradient mode.

This reserved row group was read, so this child must not be rerun. Any continuation requires a new child with a fresh heldout group and a corrected inference-only scorer. No training, runtime or time-to-quality claim was tested.

Evidence: [frozen fingerprints](../studies/neighbor-fit-160-checkpoint/fingerprints.json), [single launch record](../runs/loop/neighbor-fit-160-checkpoint.json), [measurement status](../studies/neighbor-fit-160-checkpoint/measurement.json), [frozen forecast](../predictions/neighbor-fit-160-checkpoint/forecast.json).

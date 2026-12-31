# Retrospective: stride-four spectrum forecast

The prior was 0.3333333333333333, based on an earlier designed calibration with a different spectrum. Before the new spectrum analysis, the threshold was frozen at 0.05. After the declared spectrum and Lean arithmetic were checked, the forecast was 0.1111111111111111. The runner printed the forecast value, but the deliberate-bad-implementation control failed. Forge therefore reports no numeric forecast score. Before-error and after-error are unavailable, not zero.

The failure came from treating the 9r cap as if it reached the full 384-wide target. It reaches only 288 modes. The separate pilot had width 9, where 9r reached the entire target, so it did not catch the frozen-width mismatch. The test should have parameterized the bad control's expected residual across dimensions, rather than asserting the same zero outcome in the pilot and primary run.

The failed control makes the cycle inconclusive. The raw gap agrees with the finite spectrum arithmetic but is not independent confirmation: the target was constructed from that spectrum, and the measured statistic is its direct reconstruction residual. The result says nothing about checkpoint spectra, whether the Nanochat decoder attains the bound, or downstream normalized outputs.

The process did preserve the forecast before the single run, used the bounded loop, and stopped after the invalid control. It did not run a retry. The workflow omission was not invoking `forge.py record` before execution; the outcome skeleton was generated through the CLI after the run, with no chronology field edited. A future cycle should create that skeleton at the prescribed pre-measurement stage.

Next decision: do not repair or repeat this plan. First establish availability of an existing depth-6, width-384 checkpoint. If one exists, a new child can predeclare a target construction and independent held-out group split, include a parameterized wrong-cap control, and predict a measurable gap in actual target reconstruction. If no checkpoint exists within the local budget, stop before measurement. This synthetic exercise supports no transferable Intel or training conclusion.

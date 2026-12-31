# Neighbor-fit fresh-window result

The frozen forecast predicted a +0.001 BPB gain, expected below the +0.005 BPB decision threshold. The registered test compared the fitted-neighbor mixture with dense, counts, ridge, similarity, and shuffled controls on untouched group 48.

The controls were valid. Counts was the strongest control at **1.920624231 BPB**; fitted neighbors scored **1.955307969 BPB**. Since gain is strongest-control BPB minus fit BPB, the observed gain was **-0.034683738 BPB**. The three paired document-bootstrap 95% intervals were [-0.035918960, -0.033496230], [-0.035908545, -0.033508855], and [-0.035897683, -0.033498620] BPB. Every upper endpoint was below +0.005, meeting the frozen stop criterion. Forge adjudication records a valid-control miss and a research decision of `stop`.

This is one offline conditional scoring result on a frozen update-160 checkpoint. It does not measure training quality, speed, runtime, or time to quality. The bootstrap does not estimate checkpoint or training-seed uncertainty. The full measurement, split hashes, fingerprints, and per-arm BPBs are in [the raw evidence](../studies/neighbor-fit-fresh-window/measurement.json); the ignored loop record is not used as a reference.

The earlier group-49 child remains inconclusive: its one-token window failure produced no BPB and group 49 remains retired. This fresh group-48 result is a separate frozen child, not a correction to that observation. Do not rerun or tune either child. A changed method or scope requires a new child, forecast, and untouched data.

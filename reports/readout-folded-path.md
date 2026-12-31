# Q2 folded readout path check

The frozen production-shape synthetic fixture passed direct/folded nested and static/cache parity at exactly 0.0 maximum correction and NLL error. It covered 64 positions, vocabulary 50,304, remote32, local8, all nine buckets, the archived remote-major product order, feature scaling, production-style dtype promotion, full-vocabulary normalization and invalid-input checks. The illegal local-major product implementation failed by 0.5045216977596283 logit.

This is not real N08 fitted parity. No matching fitted coefficient, intercept, mean/scale or PCA artifact exists in the searched experiment/archive records. Archived scorer source fingerprints match, and the checkpoint, tokenizer, source shards, ordered calibration/evaluation IDs and stored NLL arrays are available. Refit from the exact 1,024 calibration IDs is locally reproducible without backbone training or fresh documents, but it was not run. Original N08 fits a 256-product-plus-nine-bucket interaction head and a remote32+local224+nine-bucket additive head, each with an intercept. Its nested follow-up fits remote32+local8+nine buckets plus 256 products, and nine refit static bucket heads. The `inconclusive` outcome keeps static and timing decisions unchanged until a separate frozen replay compares reconstructed heads against stored rows and losses.

- [Plan and forecast](../plans/readout-folded-path.json)
- [Fixture and artifact evidence](../studies/readout-folded-path/measurement.json)
- [Detailed notes and arithmetic](../studies/readout-folded-path/notes.md)
- [Retrospective](../retrospectives/readout-folded-path.md)

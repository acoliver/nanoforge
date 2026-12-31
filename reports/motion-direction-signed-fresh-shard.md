# Signed-motion fresh-shard result

The new child used row-group 40 for fit and row-group 41 for test. A preflight hashed every text in the full training and prior validation shards, removed exact matches, and excluded one duplicate across the candidate groups. The resulting groups contained 1,024 fit and 1,023 test documents. Fit and test both targeted JS(160,256).

The signed arm’s MSE was 0.001554227 against 0.001450019 for D05 plus movement controls, a -7.18665% reduction. All three analysis seeds missed the 5% gate, had negative paired-bootstrap lower endpoints, and lost to the frequency-matched shuffle. It beat persistence in each seed. The result is a stop for this mechanism and setup.

The forecast, preflight hashes, raw results, and Forge adapter record are linked in the [outcome](../outcomes/motion-direction-signed-fresh-shard.json). The run used one existing d4/w256 checkpoint trajectory and one fresh shard cohort. It establishes no causal, quality, or training-speed effect. The earlier group-35/36 run remains unscored and was not rescored.

**Retrospective:** [forecast and process review](../retrospectives/motion-direction-signed-fresh-shard.md).

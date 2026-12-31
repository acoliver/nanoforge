# N08 production readout parity preflight

This preflight prepares the algebra and comparison adapter only. It does not run N08, load a checkpoint, inspect saved losses, reproduce Q2, or benchmark anything. `tools/n08_production_parity.py` uses new deterministic toy weights and emits a self-contained JSON record.

## Production contract inspected

The implementation to be guarded is `nanochat/scripts/pbf_readout_nested.py` in the sibling source checkout. `_interaction_design` promotes projected feature rows to float64 and concatenates remote32, local8, nine one-hot bucket features, then 32-by-8 products flattened in remote-major order. `_bucket_rows` calls the production `bucket_id` for positions 1 through 64 using `tokens[126 + pos]`. Prediction positions use the causal continuation alignment in `pbf_verified.causal_prediction_positions`. Nested and static correction arrays are ultimately float32 before addition to float32 replay logits and full-vocabulary `log_softmax` scoring. Static production scoring chooses one of nine separately fit remote32 heads for each bucket. The new adapter encodes these exact operations and checks correction arrays before normalized probabilities and NLL.

The proposed `tools/q2_replay.py` hook regenerates fitted heads via the production `n.run`, captures those heads, and compares `direct_nested` with `folded_nested` and `static_direct` with `static_cached` for each evaluation row. It additionally compares losses against direct and stored arrays. Its artifact fingerprint checks and storage requirements are evidence for a later run, not executed here. This preflight does not change that hook or access its referenced artifacts.

## Gates and scope

The frozen fixture gates are retained: max correction-logit absolute error <= 2e-4 and max per-row NLL absolute error <= 2e-6 nats. The probability-array gate <= 2e-6 absolute is explicit and provisional: production did not freeze a separate probability parity threshold. It is a conservative preflight check, not evidence that all backend/device reductions meet that bound. The synthetic executable reports actual discrepancies, dtypes and all controls. Its deliberately transposed local-major product must fail the correction gate. These checks establish code-path algebra on deterministic toy tensors only. They do not establish parity for N08 fitted weights, real correction tensors, production MPS arithmetic, or stored Q2 losses.

## Run and later prerequisites

From this worktree, run with the existing external environment and all temporary/cache writes on the external volume:

```sh
export TMPDIR=/Volumes/ext3/nanoforge-cache
export PYTHONPYCACHEPREFIX=/Volumes/ext3/nanoforge-cache/pycache
/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/venv/bin/python -m unittest discover -s tools -p 'test_n08_production_parity.py'
/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/venv/bin/python tools/n08_production_parity.py --measure
```

For a later real parity check, first freeze and verify source revisions and the exact original and nested ordered calibration/evaluation IDs. The exact frozen checkpoint, tokenizer/token bytes, required source shards and loss arrays must be locally available; their digests must match the existing replay contract. Reconstruct each model's calibration-only feature means/scales, PCA bases and ordering, coefficients, intercepts and ridge penalties, then save/export the actual correction tensors on identical rows. Compare direct and folded correction tensors, float32 full-support normalized probabilities and NLL per row, with exact bucket-position mapping. Compare static direct and cache on those same rows. Confirm the wrong product-order control fails. Report refitted tensors as reconstructed unless they are matched to archived tensors. Do not proceed to timing until correction, probability and stored-loss gates pass; do not treat synthetic stats as real parity evidence.

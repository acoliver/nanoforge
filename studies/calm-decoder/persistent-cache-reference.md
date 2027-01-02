# Q1 synthetic persistent-cache reference

`tools/calm_decoder_cache_reference.py` models token-prefix cache appends and truncations for both token-draft and AE-draft verification flows. The token path rolls back verifier and draft caches; the AE path rolls back the verifier cache while treating the AE proposal source as stateless. Deterministic cases compare emitted IDs with an independent full-prefix greedy sequence on first and later rejection, full-match bonus, output truncation, EOS, and multiple rounds. The mutation log is replayed against each final cache; a deliberately disabled rollback is a negative witness that fails the prefix invariant.

Counters are separate: `proposals` counts draft tokens produced, `matches` counts verified proposal matches, `verifier_calls` counts next-token oracle queries, and `emissions` counts returned tokens. Corrections and bonuses are additional fields, not matches.

Run with the pinned environment:

```sh
PYTHONPATH=tools TMPDIR=/Volumes/ext3/nanoforge-cache/tmp \
  /Volumes/ext3/acoliver/projects/nanochat-embedding-drift/venv/bin/python \
  -m unittest -v test_calm_decoder_cache_reference
```

This finite token-list adapter validates rollback bookkeeping and output control flow only. It does not exercise MLX KV tensors, cache page/layout behavior, real logits, trained models, timing, or production correctness. The pinned source and historical traces remain unchanged.

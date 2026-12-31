"""
Speculative decoding with token-level draft transformer + NanoLlama verifier.

This should have much higher acceptance than the latent draft head approach.
Verifier output is exact/identical to baseline greedy decoding.
"""

import argparse
import time

import mlx.core as mx
from mlx_lm.models.llama import Model as LlamaModel, ModelArgs
from mlx_lm.models.cache import make_prompt_cache
from tokenizers import Tokenizer

from .token_draft import TokenDraftModel

mx.set_default_device(mx.gpu)


def load_nanollama(ckpt: str) -> LlamaModel:
    args = ModelArgs(
        model_type="llama",
        hidden_size=512,
        num_hidden_layers=8,
        intermediate_size=1376,
        num_attention_heads=8,
        rms_norm_eps=1e-5,
        vocab_size=8192,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    m = LlamaModel(args)
    m.load_weights(ckpt)
    m.eval()
    return m


def load_tok(path: str):
    t = Tokenizer.from_file(path)
    v = t.get_vocab()
    return t, v["<bos>"], v["<eos>"], v["<pad>"]


def baseline_generate(llama, prompt_ids, eos_id, max_tokens=200):
    cache = make_prompt_cache(llama)
    x = mx.array([prompt_ids])
    logits = llama(x, cache=cache)
    mx.eval(logits)

    out = []
    t0 = time.perf_counter()
    next_logits = logits[:, -1, :]
    while len(out) < max_tokens:
        tid = mx.argmax(next_logits, axis=-1).item()
        out.append(tid)
        if tid == eos_id:
            break
        nxt = mx.array([[tid]])
        logits = llama(nxt, cache=cache)
        next_logits = logits[:, -1, :]
        mx.eval(next_logits)
    dt = time.perf_counter() - t0
    return out, {"tokens": len(out), "time": dt, "tok_s": len(out) / max(dt, 1e-9)}


def _trim_cache(cache, n_tokens: int):
    if n_tokens <= 0:
        return
    for c in cache:
        c.trim(n_tokens)


def speculative_generate(llama, draft, prompt_ids, eos_id, max_tokens=200, k=4):
    """
    Exact speculative decoding with persistent caches for both models.

    This avoids re-running the draft model on the full prefix each iteration,
    which is critical for realistic speed measurements.
    """
    # Verifier cache/state
    v_cache = make_prompt_cache(llama)
    x = mx.array([prompt_ids])
    v_logits = llama(x, cache=v_cache)

    # Draft cache/state
    d_cache = make_prompt_cache(draft.model)
    d_logits = draft(x, cache=d_cache)

    mx.eval(v_logits, d_logits)

    generated = []
    steps = 0
    drafted = 0
    accepted = 0
    d0_miss = 0

    t0 = time.perf_counter()

    while len(generated) < max_tokens:
        steps += 1

        # 1) Draft k tokens incrementally from draft cache
        d = []
        for _ in range(k):
            dtok = mx.argmax(d_logits[:, -1, :], axis=-1).item()
            d.append(dtok)
            d_logits = draft(mx.array([[dtok]]), cache=d_cache)
            mx.eval(d_logits)
        drafted += k

        # 2) First-token check from current verifier logits
        v0 = mx.argmax(v_logits[:, -1, :], axis=-1).item()
        if v0 != d[0]:
            d0_miss += 1
            generated.append(v0)
            if v0 == eos_id or len(generated) >= max_tokens:
                break

            # Roll back all drafted tokens (none accepted)
            _trim_cache(d_cache, k)

            # Advance both models with the verified correction token
            tok = mx.array([[v0]])
            v_logits = llama(tok, cache=v_cache)
            d_logits = draft(tok, cache=d_cache)
            mx.eval(v_logits, d_logits)
            continue

        # 3) d0 matched; verify remaining drafted tokens in one verifier pass
        d_arr = mx.array([d])
        v_step = llama(d_arr, cache=v_cache)  # (1, k, vocab)
        mx.eval(v_step)

        # v_step[:, i] predicts token after d[i]
        accept = [d[0]]
        mismatch_at = None

        for i in range(k - 1):
            vi = mx.argmax(v_step[:, i, :], axis=-1).item()
            if vi == d[i + 1]:
                accept.append(d[i + 1])
            else:
                accept.append(vi)  # verifier correction
                mismatch_at = i
                break

        if mismatch_at is not None:
            # Tokens from d[mismatch_at+1:] were wrong and must be removed
            n_reject = k - (mismatch_at + 1)
            _trim_cache(v_cache, n_reject)
            _trim_cache(d_cache, n_reject)

            # Feed correction token to both caches
            corr = accept[-1]
            corr_arr = mx.array([[corr]])
            v_logits = llama(corr_arr, cache=v_cache)
            d_logits = draft(corr_arr, cache=d_cache)
            mx.eval(v_logits, d_logits)
        else:
            # All k matched -> take verifier bonus token
            bonus = mx.argmax(v_step[:, k - 1, :], axis=-1).item()
            accept.append(bonus)

            bonus_arr = mx.array([[bonus]])
            v_logits = llama(bonus_arr, cache=v_cache)
            d_logits = draft(bonus_arr, cache=d_cache)
            mx.eval(v_logits, d_logits)

        accepted += len(accept)

        stop = False
        for t in accept:
            generated.append(t)
            if t == eos_id or len(generated) >= max_tokens:
                stop = True
                break
        if stop:
            break

    dt = time.perf_counter() - t0
    stats = {
        "tokens": len(generated),
        "time": dt,
        "tok_s": len(generated) / max(dt, 1e-9),
        "steps": steps,
        "drafted": drafted,
        "accepted": accepted,
        "accept_rate": accepted / max(drafted, 1),
        "d0_miss_rate": d0_miss / max(steps, 1),
        "tok_per_step": len(generated) / max(steps, 1),
    }
    return generated, stats


def main():
    ap = argparse.ArgumentParser(description="Token-level speculative decoding benchmark")
    ap.add_argument("--llama-checkpoint", required=True)
    ap.add_argument("--draft-path", required=True)
    ap.add_argument("--tokenizer-path", required=True)
    ap.add_argument("--prompt", default="The history of science is a story of")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    tok, bos, eos, pad = load_tok(args.tokenizer_path)
    llama = load_nanollama(args.llama_checkpoint)
    draft = TokenDraftModel.from_pretrained(args.draft_path)
    draft.eval()

    prompt_ids = [bos] + tok.encode(args.prompt).ids

    if args.benchmark:
        base_out, base_stats = baseline_generate(llama, prompt_ids, eos, args.max_tokens)
        spec_out, spec_stats = speculative_generate(llama, draft, prompt_ids, eos, args.max_tokens, args.k)

        print(f"Baseline:     {base_stats['tokens']} tok in {base_stats['time']:.3f}s ({base_stats['tok_s']:.1f} tok/s)")
        print(f"Speculative:  {spec_stats['tokens']} tok in {spec_stats['time']:.3f}s ({spec_stats['tok_s']:.1f} tok/s)")
        print(f"Speedup: {spec_stats['tok_s']/max(base_stats['tok_s'],1e-9):.2f}x")
        print(f"Output identical: {base_out == spec_out}")
        print(f"accept_rate={spec_stats['accept_rate']:.1%}, d0_miss_rate={spec_stats['d0_miss_rate']:.1%}, tok/step={spec_stats['tok_per_step']:.2f}")

        print("\n--- baseline output ---")
        print(tok.decode(base_out))
        print("\n--- speculative output ---")
        print(tok.decode(spec_out))
    else:
        out, stats = speculative_generate(llama, draft, prompt_ids, eos, args.max_tokens, args.k)
        print(tok.decode(out))
        print(stats)


if __name__ == "__main__":
    main()

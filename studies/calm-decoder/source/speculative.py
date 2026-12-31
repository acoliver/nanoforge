"""
Speculative decoding with NanoLlama + AE draft head.

The draft head predicts an AE latent vector from NanoLlama's hidden state.
The AE decoder expands the latent to 4 candidate tokens.
NanoLlama verifies all 4 in a single parallel forward pass.
Accepted tokens are emitted; rejected tokens are corrected by NanoLlama.

Quality is IDENTICAL to standalone NanoLlama (greedy) — bad drafts are
rejected, never output. Speed is up to ~2-4x faster depending on acceptance rate.

Usage:
    python -m nanocalm.speculative
        --llama-checkpoint <path-to-step_final_model.safetensors>
        --ae-path weights/nanocalm-ae
        --draft-path weights/draft-head
        --tokenizer-path mlx-pretrain/tokenizer/tokenizer.json
        --prompt "The quick brown fox"
        --max-tokens 200
        --benchmark   (runs both baseline and speculative, compares speed)
"""

import argparse
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.llama import Model as LlamaModel, ModelArgs
from mlx_lm.models.cache import make_prompt_cache

from .autoencoder import Autoencoder
from .draft_head import DraftHead

mx.set_default_device(mx.gpu)

PATCH_SIZE = 4


def load_nanollama(checkpoint_path: str) -> LlamaModel:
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
    model = LlamaModel(args)
    model.load_weights(checkpoint_path)
    model.eval()
    return model


def load_tokenizer(tokenizer_path: str):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    vocab = tok.get_vocab()
    return tok, vocab["<bos>"], vocab["<eos>"], vocab["<pad>"]


def speculative_generate(
    llama: LlamaModel,
    ae: Autoencoder,
    draft: DraftHead,
    prompt_tokens: list[int],
    max_tokens: int = 200,
    eos_id: int = 2,
) -> tuple[list[int], dict]:
    """
    Generate tokens using speculative decoding.

    Algorithm:
        1. Draft head predicts AE latent from NanoLlama hidden state
        2. AE decoder expands latent to 4 candidate tokens
        3. Check first candidate against NanoLlama's already-computed logits
        4. If first matches, feed all 4 to NanoLlama for parallel verification
        5. Accept matching prefix, use NanoLlama's correction at first mismatch
        6. Trim KV cache for rejected entries, feed correction token to advance

    Returns:
        generated_tokens: list of token IDs (not including prompt)
        stats: dict with timing and acceptance statistics
    """
    cache = make_prompt_cache(llama)
    prompt = mx.array([prompt_tokens])  # (1, prompt_len)

    # --- Prefill: process the entire prompt ---
    hidden = llama.model(prompt, cache=cache)  # (1, prompt_len, 512)
    logits = llama.model.embed_tokens.as_linear(hidden[:, -1:, :])  # (1, 1, vocab)
    last_hidden = hidden[:, -1, :]  # (1, 512)
    mx.eval(logits, last_hidden, [c.state for c in cache])

    generated = []
    total_accepted = 0
    total_drafted = 0
    total_speculation_steps = 0
    total_d0_misses = 0

    t_start = time.perf_counter()

    while len(generated) < max_tokens:
        total_speculation_steps += 1
        total_drafted += PATCH_SIZE

        # --- Draft phase ---
        z_draft = draft(last_hidden)  # (1, 128)
        z_draft = z_draft.reshape(1, 1, -1)  # (1, 1, 128)
        draft_logits = ae.decode(z_draft)  # (1, 4, vocab)
        draft_tokens = mx.argmax(draft_logits, axis=-1)[0]  # (4,)
        mx.eval(draft_tokens)

        # --- Check first draft token against NanoLlama's prediction ---
        llama_first = mx.argmax(logits[0, -1, :]).item()

        if llama_first != draft_tokens[0].item():
            # d0 failed — emit NanoLlama's token, advance normally
            total_d0_misses += 1
            generated.append(llama_first)
            if llama_first == eos_id or len(generated) >= max_tokens:
                break

            # Feed NanoLlama's token to get next hidden/logits
            next_input = mx.array([[llama_first]])
            hidden = llama.model(next_input, cache=cache)
            logits = llama.model.embed_tokens.as_linear(hidden[:, -1:, :])
            last_hidden = hidden[:, -1, :]
            mx.eval(logits, last_hidden, [c.state for c in cache])
            continue

        # --- d0 matched! Feed all 4 draft tokens for parallel verification ---
        draft_input = draft_tokens.reshape(1, PATCH_SIZE)  # (1, 4)
        hidden = llama.model(draft_input, cache=cache)  # (1, 4, 512)
        verify_logits = llama.model.embed_tokens.as_linear(hidden)  # (1, 4, vocab)
        mx.eval(verify_logits, hidden, [c.state for c in cache])

        # verify_logits[:, i, :] predicts what comes AFTER draft_tokens[i]:
        #   i=0 → check d1 | i=1 → check d2 | i=2 → check d3 | i=3 → bonus

        accepted = [draft_tokens[0].item()]  # d0 already verified
        mismatch_at = None  # index in verify_logits where mismatch occurs

        for i in range(PATCH_SIZE - 1):  # verify d1, d2, d3
            verified = mx.argmax(verify_logits[0, i, :]).item()
            if verified == draft_tokens[i + 1].item():
                accepted.append(draft_tokens[i + 1].item())
            else:
                accepted.append(verified)
                mismatch_at = i
                break

        if mismatch_at is not None:
            # Mismatch at verify_logits position `mismatch_at`.
            # Cache has 4 entries from the verification pass (d0, d1, d2, d3).
            # Everything through d_{mismatch_at} was correctly accepted.
            # d_{mismatch_at+1} was wrong — trim it and everything after.
            n_to_trim = PATCH_SIZE - (mismatch_at + 1)
            for c in cache:
                c.trim(n_to_trim)

            # Feed the correction token to advance cache & get next state
            correction = accepted[-1]
            corr_input = mx.array([[correction]])
            hidden_next = llama.model(corr_input, cache=cache)
            logits = llama.model.embed_tokens.as_linear(hidden_next[:, -1:, :])
            last_hidden = hidden_next[:, -1, :]
            mx.eval(logits, last_hidden, [c.state for c in cache])

        else:
            # All 4 matched — get bonus 5th token
            bonus = mx.argmax(verify_logits[0, PATCH_SIZE - 1, :]).item()
            accepted.append(bonus)

            # Feed bonus token to get next hidden/logits
            bonus_input = mx.array([[bonus]])
            hidden_next = llama.model(bonus_input, cache=cache)
            logits = llama.model.embed_tokens.as_linear(hidden_next[:, -1:, :])
            last_hidden = hidden_next[:, -1, :]
            mx.eval(logits, last_hidden, [c.state for c in cache])

        # Emit accepted tokens, checking for EOS and max_tokens
        total_accepted += len(accepted)
        hit_stop = False
        for tok_id in accepted:
            generated.append(tok_id)
            if tok_id == eos_id or len(generated) >= max_tokens:
                hit_stop = True
                break
        if hit_stop:
            break

    t_end = time.perf_counter()
    elapsed = t_end - t_start

    stats = {
        "tokens_generated": len(generated),
        "wall_time": elapsed,
        "tokens_per_sec": len(generated) / elapsed if elapsed > 0 else 0,
        "speculation_steps": total_speculation_steps,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "d0_miss_rate": total_d0_misses / total_speculation_steps if total_speculation_steps > 0 else 0,
        "acceptance_rate": total_accepted / total_drafted if total_drafted > 0 else 0,
        "tokens_per_step": len(generated) / total_speculation_steps if total_speculation_steps > 0 else 0,
    }
    return generated, stats


def baseline_generate(
    llama: LlamaModel,
    prompt_tokens: list[int],
    max_tokens: int = 200,
    eos_id: int = 2,
) -> tuple[list[int], dict]:
    """Standard token-by-token NanoLlama generation (baseline for comparison)."""
    cache = make_prompt_cache(llama)
    prompt = mx.array([prompt_tokens])

    # Prefill
    hidden = llama.model(prompt, cache=cache)
    logits = llama.model.embed_tokens.as_linear(hidden[:, -1:, :])
    mx.eval(logits, [c.state for c in cache])

    generated = []
    t_start = time.perf_counter()

    while len(generated) < max_tokens:
        token = mx.argmax(logits[0, -1, :]).item()
        generated.append(token)
        if token == eos_id:
            break

        next_input = mx.array([[token]])
        hidden = llama.model(next_input, cache=cache)
        logits = llama.model.embed_tokens.as_linear(hidden[:, -1:, :])
        mx.eval(logits, [c.state for c in cache])

    t_end = time.perf_counter()
    elapsed = t_end - t_start

    stats = {
        "tokens_generated": len(generated),
        "wall_time": elapsed,
        "tokens_per_sec": len(generated) / elapsed if elapsed > 0 else 0,
    }
    return generated, stats


def main():
    parser = argparse.ArgumentParser(description="Speculative decoding with NanoLlama + AE draft head")
    parser.add_argument("--llama-checkpoint", type=str, required=True)
    parser.add_argument("--ae-path", type=str, required=True)
    parser.add_argument("--draft-path", type=str, required=True)
    parser.add_argument("--tokenizer-path", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="The quick brown fox")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--benchmark", action="store_true",
                        help="Run baseline + speculative and compare speeds")
    args = parser.parse_args()

    print("Loading models...")
    llama = load_nanollama(args.llama_checkpoint)
    ae = Autoencoder.from_pretrained(args.ae_path)
    ae.freeze()
    draft = DraftHead.from_pretrained(args.draft_path)
    draft.eval()

    tok, bos, eos, pad = load_tokenizer(args.tokenizer_path)
    prompt_ids = [bos] + tok.encode(args.prompt).ids

    if args.benchmark:
        print(f"\nPrompt: \"{args.prompt}\"")
        print(f"Max tokens: {args.max_tokens}")
        print("=" * 60)

        # Warmup both paths
        _ = baseline_generate(llama, prompt_ids, max_tokens=10, eos_id=eos)
        _ = speculative_generate(llama, ae, draft, prompt_ids, max_tokens=10, eos_id=eos)

        # Baseline
        print("\n--- Baseline NanoLlama (token-by-token) ---")
        baseline_tokens, baseline_stats = baseline_generate(
            llama, prompt_ids, max_tokens=args.max_tokens, eos_id=eos
        )
        baseline_text = tok.decode(baseline_tokens)
        print(f"Tokens:  {baseline_stats['tokens_generated']}")
        print(f"Time:    {baseline_stats['wall_time']:.3f}s")
        print(f"Speed:   {baseline_stats['tokens_per_sec']:.1f} tok/s")

        # Speculative
        print("\n--- Speculative (NanoLlama + draft head) ---")
        spec_tokens, spec_stats = speculative_generate(
            llama, ae, draft, prompt_ids, max_tokens=args.max_tokens, eos_id=eos
        )
        spec_text = tok.decode(spec_tokens)
        print(f"Tokens:  {spec_stats['tokens_generated']}")
        print(f"Time:    {spec_stats['wall_time']:.3f}s")
        print(f"Speed:   {spec_stats['tokens_per_sec']:.1f} tok/s")
        print(f"d0 miss rate:      {spec_stats['d0_miss_rate']:.1%}")
        print(f"Acceptance rate:   {spec_stats['acceptance_rate']:.1%}")
        print(f"Tokens per step:   {spec_stats['tokens_per_step']:.2f}")
        print(f"Speculation steps: {spec_stats['speculation_steps']}")

        # Comparison
        print("\n--- Comparison ---")
        speedup = spec_stats['tokens_per_sec'] / baseline_stats['tokens_per_sec'] if baseline_stats['tokens_per_sec'] > 0 else 0
        print(f"Speedup: {speedup:.2f}x")
        identical = baseline_tokens == spec_tokens
        print(f"Output identical: {identical}")
        if not identical:
            min_len = min(len(baseline_tokens), len(spec_tokens))
            for i in range(min_len):
                if baseline_tokens[i] != spec_tokens[i]:
                    print(f"  First diff at pos {i}: baseline={baseline_tokens[i]}, spec={spec_tokens[i]}")
                    break
            if len(baseline_tokens) != len(spec_tokens):
                print(f"  Length: baseline={len(baseline_tokens)}, spec={len(spec_tokens)}")

        print(f"\n--- Baseline output ---\n{baseline_text}")
        print(f"\n--- Speculative output ---\n{spec_text}")

    else:
        tokens, stats = speculative_generate(
            llama, ae, draft, prompt_ids,
            max_tokens=args.max_tokens, eos_id=eos,
        )
        text = tok.decode(tokens)
        print(f"\n{args.prompt}{text}")
        print(f"\n[{stats['tokens_generated']} tokens | "
              f"{stats['tokens_per_sec']:.1f} tok/s | "
              f"acceptance {stats['acceptance_rate']:.1%} | "
              f"{stats['tokens_per_step']:.2f} tok/step]")


if __name__ == "__main__":
    main()

"""Deterministic reference paths for the fixed-prefix Q1 decoder audit.

The concept path calls the training forward pass, which owns the temporal
concept signal. The speculative adapters expose a next-target oracle.
"""


def generate_concept(model, mx, prompt, max_tokens, eos_id, patch_size, pad_id=0):
    """Generate from actual prefix rows using forward_train's target alignment."""
    prefix = list(prompt)
    if eos_id in prefix or max_tokens <= 0:
        return []
    emitted = []
    while len(emitted) < max_tokens:
        padded = prefix + [pad_id] * ((-len(prefix)) % patch_size)
        logits, *_ = model.forward_train(mx.array([padded]))
        next_id = mx.argmax(logits[:, len(prefix) - 1, :], axis=-1).item()
        emitted.append(next_id)
        if next_id == eos_id:
            break
        prefix.append(next_id)
    return emitted


def speculative_generate(verifier, draft, prompt, max_tokens, eos_id, k):
    """Greedy-equivalent reference speculation, with distinct accounting."""
    if k <= 0:
        raise ValueError("proposal width must be positive")
    prefix = list(prompt)
    emitted = []
    stats = {
        "proposals": 0,
        "verified_matches": 0,
        "corrections": 0,
        "bonuses": 0,
        "verifier_calls": 0,
        "emissions": 0,
        "truncated": 0,
    }
    if eos_id in prefix or max_tokens <= 0:
        return emitted, stats

    while len(emitted) < max_tokens:
        proposals = list(draft.propose(prefix, k))[:k]
        if not proposals:
            raise ValueError("draft must return at least one proposal")
        stats["proposals"] += len(proposals)
        round_tokens = []
        matched = 0
        correction = None
        for token in proposals:
            expected = verifier.next_token(prefix)
            stats["verifier_calls"] += 1
            if token != expected:
                correction = expected
                break
            prefix.append(token)
            round_tokens.append(token)
            matched += 1
            stats["verified_matches"] += 1
            if token == eos_id:
                break

        if round_tokens and round_tokens[-1] == eos_id:
            pass
        elif correction is not None:
            round_tokens.append(correction)
            stats["corrections"] += 1
        elif matched == len(proposals) and proposals:
            bonus = verifier.next_token(prefix)
            stats["verifier_calls"] += 1
            round_tokens.append(bonus)
            stats["bonuses"] += 1

        remaining = max_tokens - len(emitted)
        actual = round_tokens[:remaining]
        emitted.extend(actual)
        stats["truncated"] += len(round_tokens) - len(actual)
        if len(actual) < len(round_tokens):
            break
        if round_tokens and round_tokens[-1] == eos_id:
            break
        if correction == eos_id:
            break
        if stats["bonuses"] and round_tokens and round_tokens[-1] == eos_id:
            break
        # Roll forward only tokens that were emitted; the draft prefix is rebuilt
        # from this state on the next round.
        prefix = list(prompt) + emitted

    stats["emissions"] = len(emitted)
    return emitted, stats


def token_speculative_generate(verifier, draft, prompt, max_tokens, eos_id, k):
    """Token-draft path; interface kept separate from the AE draft path."""
    return speculative_generate(verifier, draft, prompt, max_tokens, eos_id, k)


def ae_speculative_generate(verifier, draft, prompt, max_tokens, eos_id, patch_size):
    """AE-draft path with its fixed proposal width."""
    return speculative_generate(verifier, draft, prompt, max_tokens, eos_id, patch_size)

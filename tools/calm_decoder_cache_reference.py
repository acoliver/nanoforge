"""Synthetic persistent-cache reference for Q1 rollback paths.

Caches contain token prefixes rather than MLX KV tensors. The adapter models
append and truncate semantics so rollback state can be checked independently
of model execution.
"""


class Cache:
    def __init__(self, tokens, broken_rollback=False):
        self.tokens = list(tokens)
        self.initial = list(tokens)
        self.broken_rollback = broken_rollback
        self.mutations = []

    def append(self, tokens):
        tokens = list(tokens)
        self.mutations.append(("append", tuple(tokens)))
        self.tokens.extend(tokens)

    def rollback(self, count):
        if count < 0 or count > len(self.tokens) - len(self.initial):
            raise ValueError("rollback exceeds speculative cache suffix")
        self.mutations.append(("rollback", count))
        if not self.broken_rollback:
            if count:
                del self.tokens[-count:]

    @property
    def expected_mutations(self):
        tokens = list(self.initial)
        for kind, value in self.mutations:
            if kind == "append":
                tokens.extend(value)
            elif value:
                del tokens[-value:]
        return tokens

    def assert_prefix(self, expected):
        if self.tokens != list(expected):
            raise AssertionError(f"cache prefix {self.tokens} != {list(expected)}")


class SequenceVerifier:
    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.calls = 0

    def next_token(self, prefix):
        self.calls += 1
        return self.sequence[len(prefix)]


class ScriptedDraft:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.proposed = 0

    def propose(self, cache, width):
        start = len(cache.tokens) - len(cache.initial)
        proposals = self._slice(start, width)
        cache.append(proposals)
        return proposals

    def propose_at(self, position, width):
        return self._slice(position, width)

    def _slice(self, position, width):
        proposals = self.tokens[position:position + width]
        if not proposals:
            raise ValueError("draft script has no proposal at this prefix")
        self.proposed += len(proposals)
        return proposals


def full_prefix_greedy(sequence, prompt, max_tokens, eos_id):
    output = []
    prefix = list(prompt)
    while len(output) < max_tokens:
        token = sequence[len(prefix)]
        output.append(token)
        prefix.append(token)
        if token == eos_id:
            break
    return output


def persistent_speculative_generate(verifier, draft, prompt, max_tokens, eos_id, width, path):
    if path not in {"token", "ae"}:
        raise ValueError("path must be 'token' or 'ae'")
    if width <= 0:
        raise ValueError("proposal width must be positive")

    prefix = list(prompt)
    verifier_cache = Cache(prefix)
    draft_cache = Cache(prefix) if path == "token" else None
    emitted = []
    stats = {
        "proposals": 0,
        "matches": 0,
        "corrections": 0,
        "bonuses": 0,
        "verifier_calls": 0,
        "emissions": 0,
        "truncated": 0,
        "rounds": 0,
        "path": path,
    }

    while len(emitted) < max_tokens:
        stats["rounds"] += 1
        base_len = len(prefix)
        if draft_cache is None:
            proposals = draft.propose_at(len(emitted), width)
        else:
            proposals = draft.propose(draft_cache, width)
        stats["proposals"] += len(proposals)
        round_tokens = []
        matches = 0
        correction = None
        saw_eos = False

        for token in proposals:
            expected = verifier.next_token(verifier_cache.tokens)
            stats["verifier_calls"] += 1
            verifier_cache.append([token])
            if token != expected:
                correction = expected
                break
            matches += 1
            round_tokens.append(token)
            stats["matches"] += 1
            if token == eos_id:
                saw_eos = True
                break

        if correction is not None:
            verifier_cache.rollback(len(verifier_cache.tokens) - (base_len + matches))
            if draft_cache is not None:
                draft_cache.rollback(len(draft_cache.tokens) - (base_len + matches))
            verifier_cache.append([correction])
            if draft_cache is not None:
                draft_cache.append([correction])
            round_tokens.append(correction)
            stats["corrections"] += 1
        elif not saw_eos and matches == len(proposals) and max_tokens - len(emitted) > matches:
            bonus = verifier.next_token(verifier_cache.tokens)
            stats["verifier_calls"] += 1
            verifier_cache.append([bonus])
            if draft_cache is not None:
                draft_cache.append([bonus])
            round_tokens.append(bonus)
            stats["bonuses"] += 1

        remaining = max_tokens - len(emitted)
        actual = round_tokens[:remaining]
        emitted.extend(actual)
        stats["truncated"] += len(round_tokens) - len(actual)
        final_prefix = prefix + actual
        verifier_cache.rollback(len(verifier_cache.tokens) - len(final_prefix))
        if draft_cache is not None:
            draft_cache.rollback(len(draft_cache.tokens) - len(final_prefix))
        verifier_cache.assert_prefix(final_prefix)
        if draft_cache is not None:
            draft_cache.assert_prefix(final_prefix)
        prefix = final_prefix

        if len(actual) < len(round_tokens) or (actual and actual[-1] == eos_id):
            break

    stats["emissions"] = len(emitted)
    caches = (verifier_cache,) if draft_cache is None else (verifier_cache, draft_cache)
    return emitted, stats, caches

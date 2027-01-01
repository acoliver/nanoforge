"""Pure identity filtering for the committed-256 child; this module reads no data."""
import hashlib
import json

TOKEN_WIDTH = 65
VOCAB_SIZE = 32768


def _text_digest(text):
    if not isinstance(text, str) or not text:
        raise ValueError('candidate text must be a nonempty string')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _token_digest(token_ids):
    payload = json.dumps(token_ids, separators=(',', ':')).encode('ascii')
    return hashlib.sha256(payload).hexdigest()


def filter_candidates(rows, exclusion_text_hashes, exclusion_token_hashes,
                      census_text_hashes, selected_text_hashes,
                      selected_token_hashes, width=TOKEN_WIDTH, vocab_size=VOCAB_SIZE):
    """Return eligible rows in source order; census every text, then select later.

    Bounds are checked for every encoded candidate, including short rows. Token
    identity is computed only after the exact-width prefix is available.
    """
    if (type(width) is not int or type(vocab_size) is not int
            or width <= 0 or vocab_size <= 0):
        raise ValueError('width and vocabulary size must be positive integers')
    eligible = []
    candidate_text = set()
    candidate_tokens = set()
    for row_index, (text, encoded) in enumerate(rows):
        text_hash = _text_digest(text)
        census_text_hashes.add(text_hash)
        ids = list(encoded)
        if any(type(token) is not int or token < 0 or token >= vocab_size for token in ids):
            raise ValueError(f'token ID out of bounds or non-integer at row {row_index}')
        if text_hash in candidate_text:
            continue
        candidate_text.add(text_hash)
        if len(ids) < width:
            continue
        token_hash = _token_digest(ids[:width])
        if (text_hash in exclusion_text_hashes or token_hash in exclusion_token_hashes
                or text_hash in selected_text_hashes or token_hash in selected_token_hashes
                or token_hash in candidate_tokens):
            continue
        candidate_tokens.add(token_hash)
        eligible.append((row_index, text, ids, text_hash, token_hash))
    return eligible


def select_first(eligible, count, selected_text_hashes, selected_token_hashes):
    """Select a bounded prefix and reject invalid bounds or cross-split overlap."""
    if type(count) is not int or count <= 0:
        raise ValueError('selection count must be a positive integer')
    if len(eligible) < count:
        raise ValueError(f'needed {count} eligible rows, found {len(eligible)}')
    selected = eligible[:count]
    text_hashes = [row[3] for row in selected]
    token_hashes = [row[4] for row in selected]
    if len(set(text_hashes)) != len(text_hashes) or len(set(token_hashes)) != len(token_hashes):
        raise ValueError('selected rows contain duplicate identities')
    if set(text_hashes) & selected_text_hashes or set(token_hashes) & selected_token_hashes:
        raise ValueError('selected split overlaps an earlier selection')
    selected_text_hashes.update(text_hashes)
    selected_token_hashes.update(token_hashes)
    return selected

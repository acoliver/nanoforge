"""Model-only bits-per-byte accounting for nanochat token labels."""

import math

import torch


def validate_token_bytes(token_bytes, vocab_size, special_token_ids):
    lengths = torch.as_tensor(token_bytes, device='cpu').reshape(-1)
    specials = set(special_token_ids)
    if lengths.numel() != vocab_size:
        raise RuntimeError('token-byte table does not match tokenizer vocabulary')
    if any(token_id < 0 or token_id >= vocab_size for token_id in specials):
        raise RuntimeError('special-token ID outside tokenizer vocabulary')
    zero_ids = set((lengths == 0).nonzero().reshape(-1).tolist())
    if zero_ids != specials:
        raise RuntimeError(f'zero-byte IDs do not match tokenizer special tokens: {sorted(zero_ids ^ specials)}')
    ordinary = torch.ones(vocab_size, dtype=torch.bool)
    if specials:
        ordinary[list(specials)] = False
    if (lengths[ordinary] <= 0).any():
        raise RuntimeError('ordinary token has a nonpositive byte length')
    return lengths


def model_only_bpb(losses, labels, token_bytes):
    """Exclude zero-byte special labels from both the bit sum and byte sum."""
    losses = torch.as_tensor(losses)
    labels = torch.as_tensor(labels, device=losses.device, dtype=torch.long)
    byte_table = torch.as_tensor(token_bytes, device=losses.device).reshape(-1)
    if losses.shape != labels.shape:
        raise RuntimeError('loss and label shapes differ')
    if ((labels < 0) | (labels >= byte_table.numel())).any():
        raise RuntimeError('label outside token-byte table')
    lengths = byte_table[labels]
    if ((lengths < 0) | ~torch.isfinite(lengths)).any():
        raise RuntimeError('invalid token byte length')
    included = lengths > 0
    if (~torch.isfinite(losses[included])).any():
        raise RuntimeError('nonfinite ordinary-token loss')
    total_bytes = int(lengths[included].sum().item())
    if total_bytes <= 0:
        raise RuntimeError('no ordinary-token bytes in BPB input')
    total_bits = float(losses[included].sum().item()) / math.log(2)
    return total_bits / total_bytes, total_bits, total_bytes

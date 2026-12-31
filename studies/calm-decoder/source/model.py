"""
NanoCALM model: Llama transformer backbone + prediction head + frozen AE decoder.

Predicts one continuous latent vector per autoregressive step, which the frozen
AE decoder maps to 4 token logits. Trained with standard cross-entropy through
the frozen decoder — the key insight that the original CALM paper missed.
"""

from dataclasses import dataclass
import math
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .autoencoder import Autoencoder, AEConfig


@dataclass
class NanoCALMConfig:
    # Transformer backbone
    vocab_size: int = 8192
    hidden_size: int = 512
    intermediate_size: int = 1376
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: int = 0  # 0 means same as num_heads
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # CALM-specific
    patch_size: int = 4
    latent_size: int = 128

    # AE path (set before training)
    ae_path: str = ""

    def save(self, path: str):
        d = {k: v for k, v in self.__dict__.items()}
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    def __post_init__(self):
        if self.num_kv_heads <= 0:
            self.num_kv_heads = self.num_heads

    @classmethod
    def load(cls, path: str) -> "NanoCALMConfig":
        with open(path) as f:
            d = json.load(f)
        return cls(**d)


# ---------------------------------------------------------------------------
# Llama transformer components
# ---------------------------------------------------------------------------


class RoPE(nn.Module):
    """Rotary position embeddings."""

    def __init__(self, dims: int, theta: float = 10000.0):
        super().__init__()
        self.dims = dims
        self.theta = theta

    def __call__(self, x: mx.array, offset: int = 0) -> mx.array:
        # x: (B, n_heads, seq_len, head_dim)
        seq_len = x.shape[2]
        half = self.dims // 2
        positions = mx.arange(offset, offset + seq_len, dtype=mx.float32)
        freqs = 1.0 / (self.theta ** (mx.arange(0, self.dims, 2, dtype=mx.float32) / self.dims))
        angles = positions[:, None] * freqs[None, :]  # (seq_len, half)

        cos_vals = mx.cos(angles)  # (seq_len, half)
        sin_vals = mx.sin(angles)

        # Broadcast: (1, 1, seq_len, half)
        cos_vals = cos_vals[None, None, :, :]
        sin_vals = sin_vals[None, None, :, :]

        x1 = x[..., :half]
        x2 = x[..., half:]
        return mx.concatenate([x1 * cos_vals - x2 * sin_vals,
                               x1 * sin_vals + x2 * cos_vals], axis=-1)


class Attention(nn.Module):
    """Multi-head attention with RoPE and KV cache support."""

    def __init__(self, config: NanoCALMConfig):
        super().__init__()
        self.n_heads = config.num_heads
        self.n_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)
        self.rope = RoPE(self.head_dim, theta=config.rope_theta)

    def __call__(
        self, x: mx.array, mask: mx.array = None, cache: tuple = None
    ) -> tuple[mx.array, tuple]:
        B, L, _ = x.shape

        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = 0
        if cache is not None:
            prev_k, prev_v = cache
            offset = prev_k.shape[2]

        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k = mx.concatenate([prev_k, k], axis=2)
            v = mx.concatenate([prev_v, v], axis=2)
        new_cache = (k, v)

        # GQA: repeat k/v heads if needed
        if self.n_kv_heads < self.n_heads:
            n_rep = self.n_heads // self.n_kv_heads
            k = mx.repeat(k, n_rep, axis=1)
            v = mx.repeat(v, n_rep, axis=1)

        # Scaled dot-product attention
        w = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        if mask is not None:
            w = w + mask
        w = mx.softmax(w, axis=-1)
        out = (w @ v).transpose(0, 2, 1, 3).reshape(B, L, -1)

        return self.o_proj(out), new_cache


class MLP(nn.Module):
    """SiLU-gated MLP (Llama style)."""

    def __init__(self, config: NanoCALMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Single transformer block: attention + MLP with pre-norm residuals."""

    def __init__(self, config: NanoCALMConfig):
        super().__init__()
        self.attention = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self, x: mx.array, mask: mx.array = None, cache: tuple = None
    ) -> tuple[mx.array, tuple]:
        # Pre-norm attention with residual
        h, new_cache = self.attention(self.input_layernorm(x), mask=mask, cache=cache)
        x = x + h

        # Pre-norm MLP with residual
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x, new_cache


# ---------------------------------------------------------------------------
# NanoCALM
# ---------------------------------------------------------------------------


class PredictionHead(nn.Module):
    """Maps transformer hidden state to a latent vector for the AE decoder."""

    def __init__(self, hidden_size: int, latent_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.up = nn.Linear(hidden_size, hidden_size)
        self.down = nn.Linear(hidden_size, latent_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(nn.silu(self.up(self.norm(x))))


class NanoCALM(nn.Module):
    """
    Continuous Autoregressive Language Model.

    Architecture:
      1. Embed 4 tokens per patch and compress to 1 vector (embed_proj)
      2. Llama transformer processes the compressed sequence (with causal attention)
      3. Prediction head maps each hidden state to a latent vector
      4. Frozen AE decoder converts latent to 4 token logits

    Training:
      - Cross-entropy loss on the 4 decoded token logits vs ground truth
      - Gradients flow through frozen AE decoder to train the head and backbone

    Inference:
      - Autoregressive: predict latent -> decode to 4 tokens -> feed back as input
    """

    def __init__(self, config: NanoCALMConfig, ae: Autoencoder):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.latent_size = config.latent_size

        # Input: embed K=4 tokens and compress to 1 position vector
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_proj = nn.Sequential(
            nn.Linear(config.patch_size * config.hidden_size, 2 * config.hidden_size),
            nn.SiLU(),
            nn.Linear(2 * config.hidden_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
        )

        # Transformer backbone
        self.layers = [TransformerBlock(config) for _ in range(config.num_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Prediction head: hidden -> latent vector
        self.pred_head = PredictionHead(config.hidden_size, config.latent_size)

        # Frozen AE decoder
        self.ae = ae
        self.ae.freeze()

    def _make_causal_mask(self, seq_len: int, offset: int = 0) -> mx.array:
        """Create causal attention mask."""
        if seq_len == 1:
            return None
        row = mx.arange(seq_len).reshape(seq_len, 1) + offset
        col = mx.arange(seq_len + offset).reshape(1, seq_len + offset)
        mask = mx.where(col <= row, 0.0, -1e9)
        return mask[None, None, :, :]  # (1, 1, seq_len, seq_len+offset)

    def backbone_forward(
        self, inputs_embeds: mx.array, cache: list = None
    ) -> tuple[mx.array, list]:
        """
        Run the transformer backbone on pre-computed embeddings.

        Args:
            inputs_embeds: (batch, seq_len, hidden_size)
            cache: list of (k, v) tuples per layer, or None.

        Returns:
            hidden_states: (batch, seq_len, hidden_size)
            new_cache: updated list of (k, v) tuples.
        """
        B, L, _ = inputs_embeds.shape
        offset = cache[0][0].shape[2] if cache is not None and cache[0] is not None else 0
        mask = self._make_causal_mask(L, offset=offset)

        x = inputs_embeds
        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            x, c = layer(x, mask=mask, cache=layer_cache)
            new_cache.append(c)

        return self.norm(x), new_cache

    def compress_patches(self, token_ids: mx.array) -> mx.array:
        """
        Embed and compress token patches into position embeddings.

        Args:
            token_ids: (batch, seq_len) where seq_len is multiple of patch_size.
        Returns:
            compressed: (batch, seq_len // patch_size, hidden_size)
        """
        B, T = token_ids.shape
        P = self.patch_size
        L = T // P

        # Embed each token
        embeds = self.embed_tokens(token_ids)  # (B, T, hidden)

        # Reshape to patches and flatten
        embeds = embeds.reshape(B, L, P * self.config.hidden_size)

        # Compress via MLP
        return self.embed_proj(embeds)  # (B, L, hidden)

    def __call__(
        self,
        input_ids: mx.array,
        targets: mx.array = None,
        cache: list = None,
    ) -> tuple[mx.array, list]:
        """
        Forward pass.

        Training mode (targets provided):
          input_ids: (B, T) — full token sequence, multiple of patch_size.
          targets: (B, T) — shifted token sequence for loss computation.
          Returns: (logits, None) where logits is (B, (T/P - 1) * P, vocab_size)

        Inference mode (no targets):
          input_ids: (B, T) — current patch tokens.
          Returns: (logits_for_next_patch, new_cache)
        """
        B = input_ids.shape[0]
        P = self.patch_size

        # Compress input patches to position embeddings
        compressed = self.compress_patches(input_ids)  # (B, L, hidden)

        if targets is not None:
            # Training: process full sequence, predict next patch at each position
            # Input patches: positions 0..L-2 predict targets at 1..L-1
            L = compressed.shape[1]
            x = compressed[:, :-1, :]  # (B, L-1, hidden)

            hidden, _ = self.backbone_forward(x, cache=None)
            z_pred = self.pred_head(hidden)  # (B, L-1, latent)

            # Decode through frozen AE to get token logits
            logits = self.ae.decode(z_pred)  # (B, (L-1)*P, vocab)

            return logits, None
        else:
            # Inference: single step, use KV cache
            hidden, new_cache = self.backbone_forward(compressed, cache=cache)
            z_pred = self.pred_head(hidden[:, -1:, :])  # (B, 1, latent)
            logits = self.ae.decode(z_pred)  # (B, P, vocab)

            return logits, new_cache

    @mx.compile
    def training_step(
        self, input_ids: mx.array, targets: mx.array, pad_id: int
    ) -> tuple[mx.array, mx.array]:
        """
        Compiled training step. Returns (loss, num_tokens).
        """
        P = self.patch_size
        B, T = input_ids.shape
        L = T // P

        # Target tokens: patches 1..L-1 flattened
        target_tokens = targets[:, P:]  # (B, (L-1)*P)

        logits, _ = self(input_ids, targets=targets)
        logits = logits.astype(mx.float32)

        # Flatten for loss
        flat_logits = logits.reshape(-1, self.config.vocab_size)
        flat_targets = target_tokens.reshape(-1)

        # Compute CE with padding mask
        loss = nn.losses.cross_entropy(flat_logits, flat_targets)
        pad_mask = (flat_targets != pad_id).astype(mx.float32)
        ntoks = pad_mask.sum()
        loss = (loss * pad_mask).sum() / mx.maximum(ntoks, 1.0)

        return loss, ntoks

    def generate(
        self,
        prompt_ids: mx.array,
        max_tokens: int = 256,
        temperature: float = 1.0,
        pad_id: int = 0,
        eos_id: int = 2,
    ) -> mx.array:
        """
        Autoregressive generation.

        Args:
            prompt_ids: (1, prompt_len) — must be multiple of patch_size.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (1.0 = no modification).
            pad_id: Padding token ID.
            eos_id: End-of-sequence token ID.

        Returns:
            generated: (1, total_len) — prompt + generated tokens.
        """
        P = self.patch_size
        B = prompt_ids.shape[0]

        # Pad prompt to multiple of patch_size
        prompt_len = prompt_ids.shape[1]
        if prompt_len % P != 0:
            pad_needed = P - (prompt_len % P)
            prompt_ids = mx.concatenate([
                prompt_ids,
                mx.full((B, pad_needed), pad_id, dtype=prompt_ids.dtype)
            ], axis=1)

        # Prefill: process all prompt patches
        compressed = self.compress_patches(prompt_ids)
        hidden, cache = self.backbone_forward(compressed, cache=None)

        # First prediction from last hidden state
        z_pred = self.pred_head(hidden[:, -1:, :])
        logits = self.ae.decode(z_pred)  # (B, P, vocab)

        all_tokens = [prompt_ids]
        tokens_generated = 0

        while tokens_generated < max_tokens:
            # Sample from logits
            if temperature <= 0:
                next_tokens = mx.argmax(logits, axis=-1)  # (B, P)
            else:
                logits_scaled = logits / temperature
                probs = mx.softmax(logits_scaled.reshape(B * P, -1), axis=-1)
                samples = mx.random.categorical(mx.log(probs + 1e-10))
                next_tokens = samples.reshape(B, P)

            all_tokens.append(next_tokens)
            tokens_generated += P

            # Check for EOS
            if mx.any(next_tokens == eos_id):
                break

            # Next step: compress new tokens and run through transformer
            compressed_new = self.compress_patches(next_tokens)  # (B, 1, hidden)
            hidden, cache = self.backbone_forward(compressed_new, cache=cache)
            z_pred = self.pred_head(hidden[:, -1:, :])
            logits = self.ae.decode(z_pred)

            mx.eval(logits)

        result = mx.concatenate(all_tokens, axis=1)

        # Strip padding tokens from the output
        return result

    def save_weights_and_config(self, path: str):
        """Save trainable weights and config."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.config.save(str(p / "config.json"))
        # Only save trainable params (exclude frozen AE)
        trainable = {}
        for name, param in tree_flatten(self.trainable_parameters()):
            trainable[name] = param
        mx.save_safetensors(str(p / "weights.safetensors"), trainable)

    @classmethod
    def from_pretrained(cls, path: str) -> "NanoCALM":
        """Load a trained NanoCALM model."""
        p = Path(path)
        config = NanoCALMConfig.load(str(p / "config.json"))

        # Load the AE
        ae = Autoencoder.from_pretrained(config.ae_path)
        model = cls(config, ae)

        # Load trainable weights
        weights = mx.load(str(p / "weights.safetensors"))
        model.load_weights(list(weights.items()), strict=False)
        return model

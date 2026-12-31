"""
NanoConceptLM: NanoLlama + Vector-Quantized Concept Module.

Inspired by ConceptLM (arxiv 2602.08984). The key insight: instead of
predicting only the next token, also predict a "concept" — a VQ-quantized
chunk representation — that provides a planning signal for generation.

Architecture:
  1. Token encoder (first 2 Llama layers): processes tokens, produces hidden states
  2. Concept pooler: mean-pools every K=4 hidden states into a concept vector
  3. VQ: snaps each concept to nearest codebook entry (makes prediction discrete)
  4. Concept predictor (2 Llama layers): autoregressively predicts next concept
  5. Concept injection: broadcast predicted concept back to token positions
  6. Token decoder (last 6 Llama layers): generates token logits with concept context
  7. LM head (tied embeddings): standard next-token prediction

Training losses:
  - L_NTP: standard next-token cross-entropy
  - L_NCP: next-concept prediction cross-entropy (over VQ codebook entries)
  - L_VQ: codebook + commitment loss for VQ training

At inference, the model generates in 4-token chunks: predict concept → decode 4 tokens.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional, Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.llama import (
    TransformerBlock,
    ModelArgs,
    create_attention_mask,
)
from mlx_lm.models.cache import KVCache


@dataclass
class ConceptConfig:
    # Backbone (same dimensions as NanoLlama)
    vocab_size: int = 8192
    hidden_size: int = 512
    intermediate_size: int = 1376
    num_heads: int = 8
    num_kv_heads: int = 8
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    # Architecture split
    n_encoder_layers: int = 2
    n_decoder_layers: int = 6
    n_concept_layers: int = 2

    # Concept module
    patch_size: int = 4
    n_vq_entries: int = 256
    vq_commitment_weight: float = 0.25

    # Loss weights
    ntp_weight: float = 1.0
    ncp_weight: float = 0.5
    vq_weight: float = 0.1

    def to_model_args(self) -> ModelArgs:
        """Convert to mlx_lm ModelArgs for building TransformerBlocks."""
        return ModelArgs(
            model_type="llama",
            hidden_size=self.hidden_size,
            num_hidden_layers=1,
            intermediate_size=self.intermediate_size,
            num_attention_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            rms_norm_eps=self.rms_norm_eps,
            vocab_size=self.vocab_size,
            tie_word_embeddings=self.tie_word_embeddings,
            rope_theta=self.rope_theta,
        )

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ConceptConfig":
        with open(path) as f:
            d = json.load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class VectorQuantizer(nn.Module):
    """
    Vector quantization with straight-through gradient estimator.

    Maps continuous concept vectors to nearest codebook entries.
    The codebook is learned via gradient descent (not EMA).
    """

    def __init__(self, n_entries: int, dim: int, commitment_weight: float = 0.25):
        super().__init__()
        self.n_entries = n_entries
        self.dim = dim
        self.commitment_weight = commitment_weight
        # Initialize codebook with small random values
        self.codebook = mx.random.normal((n_entries, dim)) * 0.02

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """
        Args:
            x: (..., dim) — continuous concept vectors

        Returns:
            z_q_st: (..., dim) — quantized vectors (straight-through gradient)
            indices: (...,) — codebook indices
            vq_loss: scalar — codebook + commitment loss
        """
        orig_shape = x.shape
        flat = x.reshape(-1, self.dim)  # (N, dim)

        # Distances: ||x - c||² = ||x||² + ||c||² - 2 * x·c
        x_sq = mx.sum(flat ** 2, axis=-1, keepdims=True)      # (N, 1)
        c_sq = mx.sum(self.codebook ** 2, axis=-1)[None, :]   # (1, K)
        dist = x_sq + c_sq - 2.0 * (flat @ self.codebook.T)   # (N, K)

        indices = mx.argmin(dist, axis=-1)     # (N,)
        z_q = self.codebook[indices]           # (N, dim)

        # Straight-through: use z_q in forward, gradient flows through x
        z_q_st = flat + mx.stop_gradient(z_q - flat)

        # Losses
        codebook_loss = mx.mean((z_q - mx.stop_gradient(flat)) ** 2)
        commitment_loss = mx.mean((mx.stop_gradient(z_q) - flat) ** 2)
        vq_loss = codebook_loss + self.commitment_weight * commitment_loss

        return (
            z_q_st.reshape(orig_shape),
            indices.reshape(orig_shape[:-1]),
            vq_loss,
        )

    def lookup(self, indices: mx.array) -> mx.array:
        """Look up codebook entries by index."""
        return self.codebook[indices]


class NanoConceptLM(nn.Module):
    """
    NanoLlama backbone enhanced with a VQ concept planning module.

    During training, the model receives three gradient signals:
      1. NTP: predict each token correctly (standard LM objective)
      2. NCP: predict the next chunk's concept (forces planning ahead)
      3. VQ:  keep codebook entries close to encoder representations

    During inference, the model generates in 4-token chunks:
      1. Encode prior tokens through the token encoder
      2. Pool into concepts and VQ-quantize
      3. Concept predictor predicts next concept
      4. Inject predicted concept and decode 4 tokens
    """

    def __init__(self, config: ConceptConfig):
        super().__init__()
        self.config = config
        model_args = config.to_model_args()

        # Shared embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Token encoder (first few layers)
        self.encoder_layers = [
            TransformerBlock(args=model_args) for _ in range(config.n_encoder_layers)
        ]
        self.encoder_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # VQ codebook
        self.vq = VectorQuantizer(
            config.n_vq_entries, config.hidden_size, config.vq_commitment_weight
        )

        # Concept predictor (separate transformer layers for concept-level sequences)
        self.concept_layers = [
            TransformerBlock(args=model_args) for _ in range(config.n_concept_layers)
        ]
        self.concept_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Project concept hidden state to codebook logits
        self.concept_head = nn.Linear(config.hidden_size, config.n_vq_entries, bias=False)

        # Concept injection projection
        self.concept_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # Token decoder (remaining layers)
        self.decoder_layers = [
            TransformerBlock(args=model_args) for _ in range(config.n_decoder_layers)
        ]
        self.decoder_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _token_mask(self, seq_len: int, cache_offset: int = 0) -> Optional[mx.array]:
        """Create causal attention mask for token-level sequences."""
        if seq_len <= 1:
            return None
        return create_attention_mask(
            mx.zeros((1, seq_len, 1)),
            [type('C', (), {'offset': cache_offset})]
        )

    def _concept_mask(self, n_concepts: int) -> Optional[mx.array]:
        """Create causal attention mask for concept-level sequences."""
        if n_concepts <= 1:
            return None
        return create_attention_mask(
            mx.zeros((1, n_concepts, 1)),
            [type('C', (), {'offset': 0})]
        )

    def forward_train(
        self,
        input_ids: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """
        Full forward pass for training.

        Args:
            input_ids: (B, T) — token IDs, T must be a multiple of patch_size

        Returns:
            logits:   (B, T, vocab) — token prediction logits
            ncp_loss: scalar — next concept prediction loss
            vq_loss:  scalar — VQ commitment + codebook loss
            ncp_acc:  scalar — concept prediction accuracy
        """
        config = self.config
        B, T = input_ids.shape
        P = config.patch_size
        n_concepts = T // P

        # --- Token Encoder ---
        h = self.embed_tokens(input_ids)  # (B, T, H)
        enc_mask = self._token_mask(T)
        for layer in self.encoder_layers:
            h = layer(h, mask=enc_mask)
        h_enc = self.encoder_norm(h)  # (B, T, H)

        # --- Concept Formation: mean-pool every P tokens ---
        h_chunked = h_enc.reshape(B, n_concepts, P, config.hidden_size)
        concepts_raw = mx.mean(h_chunked, axis=2)  # (B, n_concepts, H)

        # --- VQ ---
        concepts_q, vq_indices, vq_loss = self.vq(concepts_raw)
        # concepts_q: (B, n_concepts, H) — quantized (straight-through)
        # vq_indices: (B, n_concepts) — codebook indices

        # --- Concept Predictor (autoregressive, causal) ---
        # Input: concepts_q[:, :-1]  (predict each concept from all previous ones)
        concept_input = concepts_q[:, :-1, :]  # (B, n_concepts-1, H)
        concept_mask = self._concept_mask(n_concepts - 1)
        c = concept_input
        for layer in self.concept_layers:
            c = layer(c, mask=concept_mask)
        c = self.concept_norm(c)  # (B, n_concepts-1, H)

        # NCP logits and loss
        ncp_logits = self.concept_head(c)  # (B, n_concepts-1, n_entries)
        ncp_targets = vq_indices[:, 1:]    # (B, n_concepts-1)
        ncp_loss = nn.losses.cross_entropy(
            ncp_logits.reshape(-1, config.n_vq_entries),
            ncp_targets.reshape(-1),
            reduction="mean",
        )
        ncp_preds = mx.argmax(ncp_logits, axis=-1)
        ncp_acc = mx.mean((ncp_preds == ncp_targets).astype(mx.float32))

        # --- Concept Injection ---
        # Use PREDICTED concept for chunks 1..n_concepts-1 (shifted by 1)
        # First chunk (0) gets no concept injection (no prediction available)
        # During training: use soft concept (weighted sum via softmax over codebook)
        # This is more differentiable than hard argmax
        concept_probs = mx.softmax(ncp_logits, axis=-1)  # (B, n_concepts-1, n_entries)
        predicted_concepts = concept_probs @ self.vq.codebook  # (B, n_concepts-1, H)

        # Broadcast: each predicted concept covers P token positions
        concept_broadcast = mx.repeat(predicted_concepts, P, axis=1)  # (B, (n-1)*P, H)
        # Pad first chunk with zeros (no concept prediction for the first chunk)
        first_pad = mx.zeros((B, P, config.hidden_size))
        concept_signal = mx.concatenate([first_pad, concept_broadcast], axis=1)[:, :T, :]

        # Inject into token hidden states
        h = h_enc + self.concept_proj(concept_signal)

        # --- Token Decoder ---
        dec_mask = self._token_mask(T)
        for layer in self.decoder_layers:
            h = layer(h, mask=dec_mask)
        h = self.decoder_norm(h)

        # --- LM Head (tied embeddings) ---
        logits = self.embed_tokens.as_linear(h)  # (B, T, vocab)

        return logits, ncp_loss, vq_loss, ncp_acc

    def generate(
        self,
        prompt_ids: mx.array,
        max_tokens: int = 200,
        eos_id: int = 2,
        temperature: float = 0.8,
    ) -> list[int]:
        """
        Chunk-based autoregressive generation.

        Generates P=4 tokens per step:
          1. Encode all tokens so far
          2. Pool into concepts, VQ-quantize
          3. Predict next concept
          4. Decode next P tokens using the predicted concept
        """
        config = self.config
        P = config.patch_size
        prompt = list(prompt_ids.tolist()) if hasattr(prompt_ids, 'tolist') else list(prompt_ids)

        # Pad prompt to multiple of P
        if len(prompt) % P != 0:
            pad_n = P - (len(prompt) % P)
            prompt = [0] * pad_n + prompt

        all_tokens = list(prompt)
        generated = []

        while len(generated) < max_tokens:
            tokens = mx.array([all_tokens])  # (1, T)
            B, T = tokens.shape
            n_concepts = T // P

            # Encode
            h = self.embed_tokens(tokens)
            enc_mask = self._token_mask(T)
            for layer in self.encoder_layers:
                h = layer(h, mask=enc_mask)
            h_enc = self.encoder_norm(h)

            # Concepts
            h_chunked = h_enc.reshape(1, n_concepts, P, config.hidden_size)
            concepts_raw = mx.mean(h_chunked, axis=2)
            concepts_q, _, _ = self.vq(concepts_raw)

            # Predict next concept
            concept_mask = self._concept_mask(n_concepts)
            c = concepts_q
            for layer in self.concept_layers:
                c = layer(c, mask=concept_mask)
            c = self.concept_norm(c)
            next_concept_logits = self.concept_head(c[:, -1:, :])  # (1, 1, n_entries)
            next_concept_idx = mx.argmax(next_concept_logits, axis=-1)
            predicted_concept = self.vq.lookup(next_concept_idx)  # (1, 1, H)

            # Inject predicted concept for next chunk
            concept_broadcast = mx.repeat(predicted_concept, P, axis=1)  # (1, P, H)
            # Build full concept signal: zeros for existing chunks + prediction for next
            existing_pad = mx.zeros((1, T, config.hidden_size))
            concept_signal = mx.concatenate([existing_pad, concept_broadcast], axis=1)

            # Extend token sequence with placeholder tokens for the new chunk
            placeholder = mx.zeros((1, P), dtype=mx.int32)
            extended_tokens = mx.concatenate([tokens, placeholder], axis=1)

            # Re-encode the extended sequence
            h_ext = self.embed_tokens(extended_tokens)
            enc_mask_ext = self._token_mask(T + P)
            for layer in self.encoder_layers:
                h_ext = layer(h_ext, mask=enc_mask_ext)
            h_ext = self.encoder_norm(h_ext)

            # Add concept signal
            h_ext = h_ext + self.concept_proj(concept_signal)

            # Decode
            dec_mask_ext = self._token_mask(T + P)
            for layer in self.decoder_layers:
                h_ext = layer(h_ext, mask=dec_mask_ext)
            h_ext = self.decoder_norm(h_ext)

            # Get logits for the new chunk positions only
            chunk_logits = self.embed_tokens.as_linear(h_ext[:, T:, :])  # (1, P, vocab)

            # Sample tokens
            if temperature <= 0:
                new_tokens = mx.argmax(chunk_logits, axis=-1)[0]  # (P,)
            else:
                probs = mx.softmax(chunk_logits[0] / temperature, axis=-1)
                new_tokens = mx.array([
                    mx.random.categorical(mx.log(probs[i:i+1]))[0]
                    for i in range(P)
                ])
            mx.eval(new_tokens)

            for tok in new_tokens.tolist():
                all_tokens.append(tok)
                generated.append(tok)
                if tok == eos_id or len(generated) >= max_tokens:
                    return generated

        return generated

    def save_weights_and_config(self, path: str):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.config.save(str(p / "config.json"))
        weights = dict(tree_flatten(self.parameters()))
        mx.save_safetensors(str(p / "weights.safetensors"), weights)

    @classmethod
    def from_pretrained(cls, path: str) -> "NanoConceptLM":
        p = Path(path)
        config = ConceptConfig.load(str(p / "config.json"))
        model = cls(config)
        weights = mx.load(str(p / "weights.safetensors"))
        model.load_weights(list(weights.items()))
        return model

"""
Train NanoConceptLM from scratch on FineWeb-Edu.

Same training data and schedule as NanoLlama for fair comparison.
Trains with joint NTP + NCP + VQ losses.

Usage:
    python -m nanocalm.train_concept
        --data-path mlx-pretrain/train.jsonl
        --val-path mlx-pretrain/val.jsonl
        --tokenizer-path mlx-pretrain/tokenizer/tokenizer.json
        --output-path weights/nano-concept
        --epochs 1 --batch-size 32 --lr 6e-4
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .concept_model import NanoConceptLM, ConceptConfig

mx.set_default_device(mx.gpu)

SEQ_LEN = 1024
PATCH_SIZE = 4


def load_tokenizer(tokenizer_path: str):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    vocab = tok.get_vocab()
    return tok, vocab["<bos>"], vocab["<eos>"], vocab["<pad>"]


def load_docs(path: str, tokenizer, bos: int, eos: int, max_docs: int = 0):
    """Load and tokenize documents from JSONL."""
    docs = []
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            text = obj.get("text", "")
            tokens = tokenizer.encode(text).ids[:SEQ_LEN - 2]
            tokens = [bos] + tokens + [eos]
            if len(tokens) >= PATCH_SIZE * 2:
                docs.append(tokens)
            if max_docs > 0 and len(docs) >= max_docs:
                break
    return docs


def make_batch(docs: list, batch_size: int, pad_id: int) -> tuple[mx.array, mx.array]:
    """
    Sample a batch, pad to SEQ_LEN (must be multiple of PATCH_SIZE),
    and create targets (shifted by 1).
    """
    batch_docs = random.choices(docs, k=batch_size)
    inputs = []
    targets = []
    for doc in batch_docs:
        # Truncate to SEQ_LEN + 1 (need one extra for target shift)
        if len(doc) > SEQ_LEN + 1:
            doc = doc[:SEQ_LEN + 1]
        # Pad
        if len(doc) < SEQ_LEN + 1:
            doc = doc + [pad_id] * (SEQ_LEN + 1 - len(doc))
        inputs.append(doc[:SEQ_LEN])
        targets.append(doc[1:SEQ_LEN + 1])
    return mx.array(inputs), mx.array(targets)


def evaluate(model, val_docs, batch_size, pad_id, n_batches=20):
    """Run validation and return average metrics."""
    model.eval()
    total_ntp = 0.0
    total_ncp = 0.0
    total_ncp_acc = 0.0
    n = 0

    for _ in range(n_batches):
        inputs, targets = make_batch(val_docs, batch_size, pad_id)
        mask = (targets != pad_id).astype(mx.float32)

        logits, ncp_loss, vq_loss, ncp_acc = model.forward_train(inputs)

        # NTP loss
        flat_logits = logits.reshape(-1, model.config.vocab_size)
        flat_targets = targets.reshape(-1)
        flat_mask = mask.reshape(-1)
        ce = nn.losses.cross_entropy(flat_logits, flat_targets, reduction="none")
        ntp_loss = (ce * flat_mask).sum() / mx.maximum(flat_mask.sum(), 1.0)

        mx.eval(ntp_loss, ncp_loss, ncp_acc)
        total_ntp += ntp_loss.item()
        total_ncp += ncp_loss.item()
        total_ncp_acc += ncp_acc.item()
        n += 1

    model.train()
    return {
        "val_ntp_loss": total_ntp / n,
        "val_ppl": math.exp(min(total_ntp / n, 20)),
        "val_ncp_loss": total_ncp / n,
        "val_ncp_acc": total_ncp_acc / n,
    }


def train(args):
    print("Loading tokenizer and data...")
    tokenizer, bos, eos, pad = load_tokenizer(args.tokenizer_path)

    train_docs = load_docs(args.data_path, tokenizer, bos, eos, max_docs=args.max_docs)
    val_docs = load_docs(args.val_path, tokenizer, bos, eos, max_docs=5000)
    print(f"Train: {len(train_docs)} docs, Val: {len(val_docs)} docs")

    print("Creating NanoConceptLM...")
    config = ConceptConfig(
        vocab_size=8192,
        hidden_size=512,
        intermediate_size=1376,
        num_heads=8,
        num_kv_heads=8,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        n_concept_layers=args.n_concept_layers,
        patch_size=PATCH_SIZE,
        n_vq_entries=args.n_vq_entries,
        vq_commitment_weight=0.25,
        ntp_weight=args.ntp_weight,
        ncp_weight=args.ncp_weight,
        vq_weight=args.vq_weight,
    )
    model = NanoConceptLM(config)
    model.train()

    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"NanoConceptLM: {n_params / 1e6:.2f}M parameters")

    # Training setup
    steps_per_epoch = len(train_docs) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(200, total_steps // 10)

    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps: {total_steps}")
    print(f"Warmup: {warmup_steps} steps")

    # Cosine schedule with warmup
    warmup = optim.linear_schedule(1e-7, args.lr, warmup_steps)
    cosine = optim.cosine_decay(args.lr, total_steps - warmup_steps, args.lr * 0.1)
    schedule = optim.join_schedules([warmup, cosine], [warmup_steps])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)

    def loss_fn(model, inputs, targets, mask):
        logits, ncp_loss, vq_loss, ncp_acc = model.forward_train(inputs)

        # NTP loss (masked for padding)
        flat_logits = logits.reshape(-1, config.vocab_size)
        flat_targets = targets.reshape(-1)
        flat_mask = mask.reshape(-1)
        ce = nn.losses.cross_entropy(flat_logits, flat_targets, reduction="none")
        ntp_loss = (ce * flat_mask).sum() / mx.maximum(flat_mask.sum(), 1.0)

        total = (config.ntp_weight * ntp_loss
                 + config.ncp_weight * ncp_loss
                 + config.vq_weight * vq_loss)

        return total, (ntp_loss, ncp_loss, vq_loss, ncp_acc)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    # Training loop
    print(f"\nTraining NanoConceptLM for {args.epochs} epoch(s)")
    print(f"Batch size: {args.batch_size}, lr: {args.lr}")
    print(f"Loss weights: NTP={config.ntp_weight}, NCP={config.ncp_weight}, VQ={config.vq_weight}")
    print("=" * 70)

    best_val_loss = float("inf")
    t0 = time.time()
    running = {"ntp": 0, "ncp": 0, "vq": 0, "ncp_acc": 0, "total": 0}
    n_running = 0

    for step in range(1, total_steps + 1):
        inputs, targets = make_batch(train_docs, args.batch_size, pad)
        mask = (targets != pad).astype(mx.float32)

        (total_loss, (ntp_loss, ncp_loss, vq_loss, ncp_acc)), grads = loss_and_grad_fn(
            model, inputs, targets, mask
        )
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)

        running["total"] += total_loss.item()
        running["ntp"] += ntp_loss.item()
        running["ncp"] += ncp_loss.item()
        running["vq"] += vq_loss.item()
        running["ncp_acc"] += ncp_acc.item()
        n_running += 1

        # Log
        if step % args.log_interval == 0:
            avg = {k: v / n_running for k, v in running.items()}
            elapsed = time.time() - t0
            ppl = math.exp(min(avg["ntp"], 20))
            print(
                f"Step {step:>6d}/{total_steps} | "
                f"NTP {avg['ntp']:.3f} (ppl {ppl:.1f}) | "
                f"NCP {avg['ncp']:.3f} (acc {avg['ncp_acc']:.1%}) | "
                f"VQ {avg['vq']:.4f} | "
                f"total {avg['total']:.3f} | "
                f"{step / elapsed:.1f} steps/s"
            )
            running = {k: 0 for k in running}
            n_running = 0

        # Validation
        if step % args.val_interval == 0:
            val = evaluate(model, val_docs, min(args.batch_size, 16), pad)
            print(
                f"  VAL | NTP {val['val_ntp_loss']:.3f} (ppl {val['val_ppl']:.1f}) | "
                f"NCP {val['val_ncp_loss']:.3f} (acc {val['val_ncp_acc']:.1%})"
            )
            if val["val_ntp_loss"] < best_val_loss:
                best_val_loss = val["val_ntp_loss"]
                model.save_weights_and_config(args.output_path)
                print(f"  → saved best checkpoint (val NTP loss {best_val_loss:.3f})")

        # Periodic checkpoint
        if step % args.checkpoint_interval == 0:
            ckpt_path = f"{args.output_path}-step{step}"
            model.save_weights_and_config(ckpt_path)

    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Best val NTP loss: {best_val_loss:.3f}")
    model.save_weights_and_config(args.output_path)
    print(f"Final model saved to {args.output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train NanoConceptLM")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--val-path", type=str, required=True)
    parser.add_argument("--tokenizer-path", type=str, required=True)
    parser.add_argument("--output-path", type=str, default="weights/nano-concept")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--n-encoder-layers", type=int, default=2)
    parser.add_argument("--n-decoder-layers", type=int, default=6)
    parser.add_argument("--n-concept-layers", type=int, default=2)
    parser.add_argument("--n-vq-entries", type=int, default=256)
    parser.add_argument("--ntp-weight", type=float, default=1.0)
    parser.add_argument("--ncp-weight", type=float, default=0.5)
    parser.add_argument("--vq-weight", type=float, default=0.1)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=2000)
    parser.add_argument("--max-docs", type=int, default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

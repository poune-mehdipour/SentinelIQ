"""
SentinelIQ — Domain-adapter fine-tuning for embeddings.

Trains a LoRA adapter on top of BGE-large using contrastive loss on
enterprise-specific (query, positive_passage) pairs. Run offline; the
resulting adapter is loaded by EmbeddingService at inference time.

Usage:
    python -m embeddings.train_adapter \\
        --pairs data/training_pairs.jsonl \\
        --output ./.cache/domain-adapter

This is a real PyTorch training loop — not a wrapper around a black box.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

logger = logging.getLogger(__name__)


class PairsDataset(Dataset):
    """Loads (query, positive) pairs from a JSONL file."""

    def __init__(self, jsonl_path: Path) -> None:
        self.examples: list[tuple[str, str]] = []
        with jsonl_path.open() as f:
            for line in f:
                obj = json.loads(line)
                self.examples.append((obj["query"], obj["positive"]))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.examples[idx]


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


def encode(model, tokenizer, texts: list[str], device: torch.device) -> torch.Tensor:
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
    ).to(device)
    out = model(**enc)
    pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
    return F.normalize(pooled, p=2, dim=1)


def mnrl_loss(query_emb: torch.Tensor, passage_emb: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
    """Multiple Negatives Ranking Loss — in-batch negatives, the BGE recipe.

    For batch size N, we compute an NxN similarity matrix and treat the diagonal
    as positives, off-diagonal as negatives. Cross-entropy over the rows.
    """
    sim = query_emb @ passage_emb.T * scale  # [N, N]
    targets = torch.arange(sim.size(0), device=sim.device)
    return F.cross_entropy(sim, targets)


def collate(batch, tokenizer):
    queries, passages = zip(*batch)
    return list(queries), list(passages)


def train(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Loading base model %s", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModel.from_pretrained(args.base_model).to(device)

    # Apply LoRA via PEFT for parameter-efficient adaptation
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        peft_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query", "key", "value"],
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    except ImportError:
        logger.warning("peft not installed — fine-tuning full model (slow!)")

    dataset = PairsDataset(Path(args.pairs))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer),
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    model.train()
    global_step = 0
    for epoch in range(args.epochs):
        for queries, passages in loader:
            optimizer.zero_grad()
            q_emb = encode(model, tokenizer, queries, device)
            p_emb = encode(model, tokenizer, passages, device)
            loss = mnrl_loss(q_emb, p_emb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % args.log_every == 0:
                logger.info(
                    "epoch=%d step=%d loss=%.4f lr=%.2e",
                    epoch, global_step, loss.item(), scheduler.get_last_lr()[0],
                )

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("Saving adapter to %s", out)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    logger.info("Done.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True, help="Path to training_pairs.jsonl")
    p.add_argument("--base-model", default="BAAI/bge-large-en-v1.5")
    p.add_argument("--output", default="./.cache/domain-adapter")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--log-every", type=int, default=20)
    train(p.parse_args())


if __name__ == "__main__":
    main()

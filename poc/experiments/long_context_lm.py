"""A structured-copy language task: loss, decode speed and memory side by side."""

import time
from typing import Any

import torch
from torch.nn import functional as F

from ..attention import ModelConfig, build_model, memory_bytes
from ..environment import device, synchronize
from .base import Experiment

SYMBOLS = 16
SEP = 16
COPY = 32  # symbols to copy
MODELS = ("Softmax MHA", "MLA", "Linear attention", "Gated DeltaNet", "3:1 Hybrid")
STEPS = 600
BATCH = 64
DECODE_TOKENS = 32
CONTEXT = 4096


def make_copy_batch(batch: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """[x1..x32, SEP, x1..x32]. Loss is scored on the second half, which must repeat the first."""
    x = torch.randint(0, SYMBOLS, (batch, COPY), generator=generator)
    sep = torch.full((batch, 1), SEP)
    seq = torch.cat([x, sep, x], dim=1)
    inputs, targets = seq[:, :-1], seq[:, 1:].clone()
    targets[:, :COPY] = -100  # only the copied half is scored
    return inputs, targets


@torch.no_grad()
def evaluate(model: torch.nn.Module, dev: str) -> dict[str, float]:
    model.eval()
    g = torch.Generator().manual_seed(999)
    x, y = make_copy_batch(512, g)
    logits = model(x.to(dev))
    y = y.to(dev)
    mask = y != -100
    loss = F.cross_entropy(logits.reshape(-1, SYMBOLS + 1), y.reshape(-1), ignore_index=-100)
    acc = (logits.argmax(-1)[mask] == y[mask]).float().mean()
    model.train()
    return {"loss": float(loss), "accuracy": float(acc)}


def decode_speed(model: torch.nn.Module, dev: str, context: int) -> float:
    """Milliseconds per generated token after a context of `context` tokens."""
    model.eval()
    token = torch.zeros(1, dtype=torch.long, device=dev)
    with torch.no_grad():
        # read the context in one pass per layer, then decode one token at a time
        _, caches = model.prefill(torch.zeros(1, context, dtype=torch.long, device=dev))
        synchronize(dev)
        start = time.perf_counter()
        for j in range(DECODE_TOKENS):
            logits, caches = model.step(token, caches, context + j)
            token = logits.argmax(-1)
        synchronize(dev)
    model.train()
    return (time.perf_counter() - start) / DECODE_TOKENS * 1000


def train_one(name: str, dev: str) -> dict[str, Any]:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=SYMBOLS + 1, d_model=64, n_layers=4, n_heads=4,
                      max_len=CONTEXT + DECODE_TOKENS + 2)
    model = build_model(name, cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS, pct_start=0.1)
    g = torch.Generator().manual_seed(123)
    start = time.perf_counter()
    for _ in range(STEPS):
        x, y = make_copy_batch(BATCH, g)
        loss = F.cross_entropy(
            model(x.to(dev)).reshape(-1, cfg.vocab_size), y.to(dev).reshape(-1), ignore_index=-100
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_seconds = time.perf_counter() - start
    scores = evaluate(model, dev)
    return {
        "model": name,
        "loss": scores["loss"],
        "accuracy": scores["accuracy"],
        "parameters": model.n_parameters(),
        "train_seconds": round(train_seconds, 1),
        "decode_ms_per_token_at_context": decode_speed(model, dev, CONTEXT),
        "memory_bytes_at_context_fp16": memory_bytes(model, CONTEXT, dtype_bytes=2),
        "memory_bytes_at_1m_fp16": memory_bytes(model, 1_048_576, dtype_bytes=2),
    }


class LongContextLM(Experiment):
    name = "06_long_context_lm"

    def run(self) -> dict[str, Any]:
        dev = device()
        runs = [train_one(m, dev) for m in MODELS]
        return {
            "setup": {
                "task": "copy 32 random symbols after a separator",
                "symbols": SYMBOLS,
                "copy_length": COPY,
                "steps": STEPS,
                "batch": BATCH,
                "context_for_decode": CONTEXT,
                "device": dev,
            },
            "runs": runs,
        }

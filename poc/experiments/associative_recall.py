"""Multi-query associative recall: can a fixed-size state remember many key-value pairs?"""

import time
from typing import Any

import torch
from torch.nn import functional as F

from ..attention import ModelConfig, build_model
from ..environment import device
from .base import Experiment

N_KEYS = 32
N_VALUES = 32
PAIRS = (4, 8, 12, 16, 24)
MODELS = ("Softmax MHA", "Linear attention", "Gated DeltaNet", "3:1 Hybrid")
STEPS = 800
BATCH = 64
SEEDS = (0,)
EVAL_BATCH = 512
LAYERS = 2  # two layers are enough for an induction head, and keep the state small
D_STATE = 16  # head size of the recurrent mixers: the fixed state has 4 x 16 x 16 numbers
LR = 2e-3


def make_batch(
    batch: int, pairs: int, generator: torch.Generator, queries: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens: k1 v1 k2 v2 ... then q1 a1 q2 a2 ... Keys 0..31, values 32..63.

    The answer positions hold the value written after that query's key earlier.
    Returns inputs and targets; targets are -100 except at answer positions.
    """
    queries = queries or pairs
    keys = torch.stack([torch.randperm(N_KEYS, generator=generator)[:pairs] for _ in range(batch)])
    values = torch.randint(0, N_VALUES, (batch, pairs), generator=generator) + N_KEYS
    order = torch.stack(
        [torch.randperm(pairs, generator=generator)[:queries] for _ in range(batch)]
    )
    q = torch.gather(keys, 1, order)
    a = torch.gather(values, 1, order)
    prefix = torch.stack([keys, values], dim=2).reshape(batch, 2 * pairs)
    suffix = torch.stack([q, a], dim=2).reshape(batch, 2 * queries)
    seq = torch.cat([prefix, suffix], dim=1)
    inputs, targets = seq[:, :-1], seq[:, 1:].clone()
    mask = torch.zeros_like(targets, dtype=torch.bool)
    mask[:, 2 * pairs :: 2] = True  # positions whose next token is an answer
    targets[~mask] = -100
    return inputs, targets


def train_one(name: str, pairs: int, seed: int, dev: str, steps: int = STEPS) -> dict[str, Any]:
    torch.manual_seed(seed)
    length = 4 * pairs
    cfg = ModelConfig(
        vocab_size=N_KEYS + N_VALUES,
        d_model=64,
        n_layers=LAYERS,
        n_heads=4,
        d_state=D_STATE,
        max_len=length + 8,
    )
    model = build_model(name, cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(1000 + seed)
    start = time.perf_counter()
    model.train()
    loss = torch.zeros(())
    for _ in range(steps):
        x, y = make_batch(BATCH, pairs, gen)
        x, y = x.to(dev), y.to(dev)
        loss = F.cross_entropy(
            model(x).reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    seconds = time.perf_counter() - start
    acc = evaluate(model, pairs, dev, seed)
    return {
        "model": name,
        "pairs": pairs,
        "length": length,
        "seed": seed,
        "accuracy": acc,
        "parameters": model.n_parameters(),
        "layers": list(model.layer_kinds),
        "train_seconds": round(seconds, 1),
        "final_loss": float(loss.detach().item()),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    pairs: int,
    dev: str,
    seed: int,
    queries: int | None = None,
    eval_pairs: int | None = None,
) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(50_000 + seed)
    x, y = make_batch(EVAL_BATCH, eval_pairs or pairs, gen, queries)
    x, y = x.to(dev), y.to(dev)
    pred = model(x).argmax(-1)
    mask = y != -100
    acc = float((pred[mask] == y[mask]).float().mean().item())
    model.train()
    return acc


class AssociativeRecall(Experiment):
    name = "04_associative_recall"

    def run(self) -> dict[str, Any]:
        dev = device()
        runs = []
        for pairs in PAIRS:
            for name in MODELS:
                for seed in SEEDS:
                    runs.append(train_one(name, pairs, seed, dev))
        return {
            "setup": {
                "keys": N_KEYS,
                "values": N_VALUES,
                "pairs": list(PAIRS),
                "steps": STEPS,
                "batch": BATCH,
                "seeds": list(SEEDS),
                "d_model": 64,
                "layers": LAYERS,
                "heads": 4,
                "d_state": D_STATE,
                "learning_rate": LR,
                "qk_norm": True,
                "device": dev,
                "chance_accuracy": 1 / N_VALUES,
                "note": (
                    "With 2 layers the 3:1 pattern (three Gated DeltaNet layers, one MLA layer) "
                    "places only Gated DeltaNet layers, so here the hybrid is pure Gated DeltaNet."
                ),
            },
            "runs": runs,
        }

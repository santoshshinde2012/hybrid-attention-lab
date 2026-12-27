"""Your first hybrid model, next to plain softmax attention.

Run it with: python examples/first_model.py

The task: a short list of key-value pairs, then questions about those keys.
Example: 3 7 5 2 ? 5 -> 2. The model must remember which value followed each key.
Nothing is downloaded. Both models are small and train from scratch in under a minute.
"""

import time

import torch
from torch.nn import functional as F

from poc.attention import ModelConfig, build_model
from poc.environment import device
from poc.experiments.associative_recall import N_KEYS, N_VALUES, evaluate, make_batch

PAIRS = 16
STEPS = 800
DEV = device()


def train(name: str) -> tuple[float, float]:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=N_KEYS + N_VALUES, d_model=64, n_layers=2, n_heads=4,
                      d_state=16, max_len=4 * PAIRS + 8)
    model = build_model(name, cfg).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=STEPS, pct_start=0.1)
    gen = torch.Generator().manual_seed(1000)
    start = time.perf_counter()
    for _ in range(STEPS):
        x, y = make_batch(64, PAIRS, gen)
        loss = F.cross_entropy(
            model(x.to(DEV)).reshape(-1, cfg.vocab_size), y.to(DEV).reshape(-1), ignore_index=-100
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return evaluate(model, PAIRS, DEV, 0), time.perf_counter() - start


print(f"Device: {DEV}. Remember {PAIRS} key-value pairs, with a state size of 16 per head.")
for name in ("Softmax MHA", "Linear attention"):
    accuracy, seconds = train(name)
    print(f"{name:18s} recall accuracy {accuracy:.3f}   ({seconds:.1f} s)")
print(f"Guessing would score about {1 / N_VALUES:.3f}.")

"""Token-by-token decode latency and throughput across context lengths."""

import time
from typing import Any

import torch

from ..attention import ModelConfig, build_model
from ..environment import device, synchronize
from .base import Experiment

LENGTHS = (256, 1024, 2048, 4096)
MODELS = ("Softmax MHA", "GQA", "MLA", "Gated DeltaNet", "3:1 Hybrid")
DECODE_TOKENS = 16
REPEATS = 2


def prefill(model: torch.nn.Module, prompt: torch.Tensor) -> list[Any]:
    """Build the decode cache by reading the prompt in one pass per layer."""
    _, caches = model.prefill(prompt)
    return caches


def time_decode(name: str, length: int, dev: str) -> dict[str, float]:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, d_model=256, n_layers=8, n_heads=8, d_latent=128,
                      max_len=length + DECODE_TOKENS + 1)
    model = build_model(name, cfg).to(dev).eval()
    prompt = torch.randint(0, 64, (1, length), device=dev)
    best_decode = float("inf")
    best_prefill = float("inf")
    with torch.no_grad():
        for _ in range(REPEATS):
            synchronize(dev)
            start = time.perf_counter()
            caches = prefill(model, prompt)
            synchronize(dev)
            best_prefill = min(best_prefill, time.perf_counter() - start)
            token = torch.zeros(1, dtype=torch.long, device=dev)
            synchronize(dev)
            start = time.perf_counter()
            for j in range(DECODE_TOKENS):
                logits, caches = model.step(token, caches, length + j)
                token = logits.argmax(-1)
            synchronize(dev)
            best_decode = min(best_decode, time.perf_counter() - start)
    ms = best_decode / DECODE_TOKENS * 1000
    cache_bytes = sum(
        c.nbytes()
        + (h.numel() * h.element_size() if (h := getattr(c, "history", None)) is not None else 0)
        for c in caches
    )
    return {
        "ms_per_token": ms,
        "tokens_per_second": 1000 / ms,
        "prefill_seconds": best_prefill,
        "cache_bytes": float(cache_bytes),
        "parameters": float(model.n_parameters()),
    }


class DecodeLatency(Experiment):
    name = "03_decode_latency"

    def run(self) -> dict[str, Any]:
        dev = device()
        rows = []
        for n in LENGTHS:
            for m in MODELS:
                rows.append({"model": m, "length": n, "device": dev, **time_decode(m, n, dev)})
        return {
            "setup": {
                "d_model": 256,
                "layers": 8,
                "heads": 8,
                "decode_tokens": DECODE_TOKENS,
                "repeats": REPEATS,
                "device": dev,
                "timing": "best of repeats, after reading the prompt in one pass per layer",
            },
            "runs": rows,
        }

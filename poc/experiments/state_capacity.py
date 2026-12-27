"""Memory capacity and decay: how many pairs fit in a fixed state, and what happens on overwrite."""

from typing import Any

import torch

from ..attention.recurrent import recurrent_scan
from .base import Experiment

DIMS = (4, 8, 16, 32)
LOADS = (2, 4, 8, 16, 32, 64, 128)
RULES = ("linear", "gated_linear", "delta", "gated_delta")
OVERWRITES = 3
TRIALS = 64
DECAY = 0.99


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def recall_trial(rule: str, d: int, n: int, seed: int, collision: float) -> float:
    """Write n key-value pairs, then read every key. Returns mean cosine similarity to the value.

    collision mixes each key with a shared random direction, so keys overlap more.
    """
    g = torch.Generator().manual_seed(seed)
    keys = unit(torch.randn(TRIALS, n, d, generator=g))
    if collision > 0:
        shared = unit(torch.randn(TRIALS, 1, d, generator=g))
        keys = unit((1 - collision) * keys + collision * shared)
    values = unit(torch.randn(TRIALS, n, d, generator=g))
    # write all pairs, then read every key from the final state (reading does not write)
    alpha = torch.full((TRIALS, 1, n), DECAY)
    beta = torch.ones(TRIALS, 1, n)
    _, state = recurrent_scan(
        keys[:, None], keys[:, None], values[:, None], alpha, beta, rule  # type: ignore[arg-type]
    )
    read = torch.einsum("bkd,bnk->bnd", state[:, 0], keys)
    return float(torch.nn.functional.cosine_similarity(read, values, dim=-1).mean())


def overwrite_trial(rule: str, d: int, seed: int) -> dict[str, float]:
    """One key is written OVERWRITES times with new values, among other pairs. Read it last."""
    g = torch.Generator().manual_seed(seed)
    n_other = d  # as many other pairs as dimensions
    keys = unit(torch.randn(TRIALS, n_other + 1, d, generator=g))
    target = keys[:, :1]
    others = keys[:, 1:]
    other_values = unit(torch.randn(TRIALS, n_other, d, generator=g))
    versions = unit(torch.randn(TRIALS, OVERWRITES, d, generator=g))
    # sequence: target v1, others..., target v2, target v3, then query target
    ks = [target, others]
    vs = [versions[:, :1], other_values]
    for j in range(1, OVERWRITES):
        ks.append(target)
        vs.append(versions[:, j : j + 1])
    k = torch.cat(ks, dim=1)
    v = torch.cat(vs, dim=1)
    t = k.shape[1]
    alpha = torch.full((TRIALS, 1, t), DECAY)
    beta = torch.ones(TRIALS, 1, t)
    _, state = recurrent_scan(
        k[:, None], k[:, None], v[:, None], alpha, beta, rule  # type: ignore[arg-type]
    )
    read = torch.einsum("bkd,bqk->bqd", state[:, 0], target)[:, 0]
    latest = torch.nn.functional.cosine_similarity(read, versions[:, -1], dim=-1).mean()
    first = torch.nn.functional.cosine_similarity(read, versions[:, 0], dim=-1).mean()
    return {"cosine_to_latest": float(latest), "cosine_to_first": float(first)}


class StateCapacity(Experiment):
    name = "05_state_capacity"

    def run(self) -> dict[str, Any]:
        capacity = []
        for d in DIMS:
            for n in LOADS:
                row: dict[str, Any] = {"d_state": d, "pairs": n}
                for rule in RULES:
                    row[rule] = recall_trial(rule, d, n, seed=d * 100 + n, collision=0.0)
                capacity.append(row)
        collisions = []
        for c in (0.0, 0.25, 0.5, 0.75):
            row = {"collision": c, "d_state": 16, "pairs": 16}
            for rule in RULES:
                row[rule] = recall_trial(rule, 16, 16, seed=7, collision=c)
            collisions.append(row)
        overwrites = {rule: overwrite_trial(rule, 16, seed=3) for rule in RULES}
        return {
            "setup": {
                "dims": list(DIMS),
                "loads": list(LOADS),
                "trials": TRIALS,
                "decay_alpha": DECAY,
                "delta_beta": 1.0,
                "overwrites": OVERWRITES,
                "metric": "mean cosine similarity between the read vector and the stored value",
            },
            "capacity": capacity,
            "collisions": collisions,
            "overwrites": overwrites,
        }

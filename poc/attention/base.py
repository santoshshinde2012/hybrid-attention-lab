"""The contract every sequence mixer follows, and the caches it carries while decoding."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn


@dataclass
class KVCache:
    """Softmax-style memory: every past key and value is kept. Grows with the sequence."""

    keys: Tensor  # (batch, kv_heads, time, d_k)
    values: Tensor  # (batch, kv_heads, time, d_v)

    @property
    def length(self) -> int:
        return int(self.keys.shape[2])

    def nbytes(self) -> int:
        return self.keys.numel() * self.keys.element_size() + (
            self.values.numel() * self.values.element_size()
        )


@dataclass
class LatentCache:
    """MLA memory: only the small latent vector c of each past token is kept."""

    latents: Tensor  # (batch, time, d_latent)

    @property
    def length(self) -> int:
        return int(self.latents.shape[1])

    def nbytes(self) -> int:
        return self.latents.numel() * self.latents.element_size()


@dataclass
class RecurrentState:
    """Linear-attention memory: one fixed-size matrix per head, whatever the length."""

    state: Tensor  # (batch, heads, d_k, d_v)

    @property
    def length(self) -> int:
        return -1  # the state does not record how many tokens it has seen

    def nbytes(self) -> int:
        return self.state.numel() * self.state.element_size()


Cache = KVCache | LatentCache | RecurrentState


class SequenceMixer(nn.Module, ABC):
    """Mixes information across time. Every mixer can run on a whole sequence (training)
    or one token at a time with a cache (decoding), and both must give the same answer."""

    label: str
    kind: ClassVar[str]  # "softmax" or "recurrent"

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """x: (batch, time, d_model) -> (batch, time, d_model), causal."""

    @abstractmethod
    def empty_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Cache:
        """A cache for a new sequence."""

    @abstractmethod
    def step(self, x_t: Tensor, cache: Cache) -> tuple[Tensor, Cache]:
        """One new token x_t: (batch, d_model). Returns the output and the updated cache."""

    def prefill(self, x: Tensor) -> tuple[Tensor, Cache]:
        """Read a prompt one token at a time, building the cache. Returns outputs and cache."""
        cache = self.empty_cache(x.shape[0], x.device, x.dtype)
        outs = []
        for t in range(x.shape[1]):
            out, cache = self.step(x[:, t], cache)
            outs.append(out)
        return torch.stack(outs, dim=1), cache

    def cache_bytes_per_token(self, dtype_bytes: int = 2) -> float:
        """How many bytes the cache grows by for each new token (0 for a fixed state)."""
        return 0.0

    def state_bytes(self, dtype_bytes: int = 2) -> float:
        """Fixed bytes kept per sequence, for recurrent mixers (0 for softmax mixers)."""
        return 0.0

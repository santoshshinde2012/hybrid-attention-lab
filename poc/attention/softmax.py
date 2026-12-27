"""Softmax attention with an explicit KV cache: multi-head, grouped-query and latent."""

from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import Cache, KVCache, LatentCache, SequenceMixer


def causal_softmax_attention(q: Tensor, k: Tensor, v: Tensor, offset: int = 0) -> Tensor:
    """q: (b, h, tq, d), k and v: (b, h, tk, d). Query i may see keys up to i + offset."""
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    tq, tk = q.shape[2], k.shape[2]
    qi = torch.arange(tq, device=q.device)[:, None] + offset
    ki = torch.arange(tk, device=q.device)[None, :]
    scores = scores.masked_fill(ki > qi, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def repeat_kv(x: Tensor, groups: int) -> Tensor:
    """Share each KV head with `groups` query heads."""
    if groups == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, groups, t, d).reshape(b, h * groups, t, d)


class SoftmaxAttention(SequenceMixer):
    """Multi-head attention. With fewer KV heads than query heads it becomes GQA."""

    label: str = "Softmax MHA"
    kind: ClassVar[str] = "softmax"

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None) -> None:
        super().__init__(d_model)
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        if n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.d_head, bias=False)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.d_head, bias=False)
        self.w_o = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        if self.n_kv_heads != n_heads:
            self.label = "GQA"
        # QK-norm: rescale each query and key to a learned length, so scores cannot blow up
        self.q_norm = nn.RMSNorm(self.d_head)
        self.k_norm = nn.RMSNorm(self.d_head)

    def _split(self, x: Tensor, heads: int) -> Tensor:
        b, t, _ = x.shape
        return x.view(b, t, heads, self.d_head).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        q = self.q_norm(self._split(self.w_q(x), self.n_heads))
        k = self.k_norm(self._split(self.w_k(x), self.n_kv_heads))
        v = self._split(self.w_v(x), self.n_kv_heads)
        groups = self.n_heads // self.n_kv_heads
        out = causal_softmax_attention(q, repeat_kv(k, groups), repeat_kv(v, groups))
        b, _, t, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(b, t, -1))

    def empty_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Cache:
        shape = (batch, self.n_kv_heads, 0, self.d_head)
        return KVCache(
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(shape, device=device, dtype=dtype),
        )

    def step(self, x_t: Tensor, cache: Cache) -> tuple[Tensor, Cache]:
        assert isinstance(cache, KVCache)
        x = x_t[:, None]
        q = self.q_norm(self._split(self.w_q(x), self.n_heads))
        k = torch.cat([cache.keys, self.k_norm(self._split(self.w_k(x), self.n_kv_heads))], dim=2)
        v = torch.cat([cache.values, self._split(self.w_v(x), self.n_kv_heads)], dim=2)
        groups = self.n_heads // self.n_kv_heads
        scores = q @ repeat_kv(k, groups).transpose(-1, -2) / self.d_head**0.5
        out = torch.softmax(scores, dim=-1) @ repeat_kv(v, groups)
        b = x.shape[0]
        return self.w_o(out.transpose(1, 2).reshape(b, -1)), KVCache(k, v)


    def prefill(self, x: Tensor) -> tuple[Tensor, Cache]:
        """Read a whole prompt in one pass. Same result as calling step on each token."""
        q = self.q_norm(self._split(self.w_q(x), self.n_heads))
        k = self.k_norm(self._split(self.w_k(x), self.n_kv_heads))
        v = self._split(self.w_v(x), self.n_kv_heads)
        groups = self.n_heads // self.n_kv_heads
        out = causal_softmax_attention(q, repeat_kv(k, groups), repeat_kv(v, groups))
        b, _, t, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(b, t, -1)), KVCache(k, v)

    def cache_bytes_per_token(self, dtype_bytes: int = 2) -> float:
        return 2.0 * self.n_kv_heads * self.d_head * dtype_bytes


class MultiHeadLatentAttention(SequenceMixer):
    """MLA: keys and values come from one small latent vector c = x W_down.

    Only c is cached. When a token is read, k and v are rebuilt from c, or, the same thing,
    the up-projections are folded into the query and the output (weight absorption).
    """

    label: str = "MLA"
    kind: ClassVar[str] = "softmax"

    def __init__(self, d_model: int, n_heads: int, d_latent: int) -> None:
        super().__init__(d_model)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_latent = d_latent
        self.w_q = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.w_down = nn.Linear(d_model, d_latent, bias=False)
        self.w_uk = nn.Linear(d_latent, n_heads * self.d_head, bias=False)
        self.w_uv = nn.Linear(d_latent, n_heads * self.d_head, bias=False)
        self.w_o = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        self.k_norm = nn.RMSNorm(self.d_head)

    def _heads(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        c = self.w_down(x)
        q = self.q_norm(self._heads(self.w_q(x)))
        k = self.k_norm(self._heads(self.w_uk(c)))
        v = self._heads(self.w_uv(c))
        out = causal_softmax_attention(q, k, v)
        b, _, t, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(b, t, -1))

    def empty_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Cache:
        return LatentCache(torch.zeros(batch, 0, self.d_latent, device=device, dtype=dtype))

    def step(self, x_t: Tensor, cache: Cache) -> tuple[Tensor, Cache]:
        assert isinstance(cache, LatentCache)
        c = torch.cat([cache.latents, self.w_down(x_t)[:, None]], dim=1)
        q = self.q_norm(self._heads(self.w_q(x_t[:, None])))
        k = self.k_norm(self._heads(self.w_uk(c)))
        v = self._heads(self.w_uv(c))
        scores = q @ k.transpose(-1, -2) / self.d_head**0.5
        out = torch.softmax(scores, dim=-1) @ v
        b = x_t.shape[0]
        return self.w_o(out.transpose(1, 2).reshape(b, -1)), LatentCache(c)


    def prefill(self, x: Tensor) -> tuple[Tensor, Cache]:
        """Read a whole prompt in one pass and keep only the latent vectors."""
        c = self.w_down(x)
        q = self.q_norm(self._heads(self.w_q(x)))
        k = self.k_norm(self._heads(self.w_uk(c)))
        v = self._heads(self.w_uv(c))
        out = causal_softmax_attention(q, k, v)
        b, _, t, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(b, t, -1)), LatentCache(c)

    def absorbed_step(self, x_t: Tensor, cache: Cache) -> tuple[Tensor, Cache]:
        """Same result as step, computed in latent space (weight absorption).

        Without QK-norm, score_h = q_h . (W_uk_h c) = (W_uk_h^T q_h) . c, and the weighted
        sum of values W_uv_h c equals W_uv_h times the weighted sum of latents.
        QK-norm rescales each rebuilt key, so the cached latent is expanded back to keys
        before the norm. The values are still mixed in latent space.
        """
        assert isinstance(cache, LatentCache)
        c = torch.cat([cache.latents, self.w_down(x_t)[:, None]], dim=1)
        q = self.q_norm(self._heads(self.w_q(x_t[:, None])))
        k = self.k_norm(self._heads(self.w_uk(c)))
        scores = q @ k.transpose(-1, -2) / self.d_head**0.5
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.einsum("bhqt,btc->bhqc", weights, c)[:, :, 0]
        b = x_t.shape[0]
        h, dh, dc = self.n_heads, self.d_head, self.d_latent
        uv = self.w_uv.weight.view(h, dh, dc)
        out = torch.einsum("bhc,hdc->bhd", mixed, uv)
        return self.w_o(out.reshape(b, h * dh)), LatentCache(c)

    def cache_bytes_per_token(self, dtype_bytes: int = 2) -> float:
        return float(self.d_latent * dtype_bytes)


def normalize_keys(x: Tensor) -> Tensor:
    return F.normalize(x, dim=-1)

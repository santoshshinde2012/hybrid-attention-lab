"""Linear recurrent mixers: vanilla linear attention and Gated DeltaNet.

Both keep one matrix S per head, shaped (d_k, d_v). Reading is o = S^T q.
"""

from typing import ClassVar, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import Cache, RecurrentState, SequenceMixer

Rule = Literal["linear", "gated_linear", "delta", "gated_delta"]


def recurrent_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | None,
    beta: Tensor | None,
    rule: Rule,
    state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Run a linear recurrence token by token.

    q, k: (b, h, t, d_k), v: (b, h, t, d_v), alpha and beta: (b, h, t).
    Returns outputs (b, h, t, d_v) and the final state (b, h, d_k, d_v).

    linear:       S_t = S_{t-1} + k_t v_t^T
    gated_linear: S_t = alpha_t S_{t-1} + k_t v_t^T
    delta:        S_t = S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T
    gated_delta:  S_t = alpha_t S_{t-1} + beta_t k_t (v_t - alpha_t S_{t-1}^T k_t)^T
    """
    b, h, t, dk = k.shape
    dv = v.shape[-1]
    s = k.new_zeros(b, h, dk, dv) if state is None else state
    outs = []
    for i in range(t):
        k_i, v_i, q_i = k[:, :, i], v[:, :, i], q[:, :, i]
        if rule in ("gated_linear", "gated_delta"):
            assert alpha is not None
            s = alpha[:, :, i, None, None] * s
        if rule == "linear" or rule == "gated_linear":
            s = s + k_i[..., :, None] * v_i[..., None, :]
        else:
            assert beta is not None
            old = (s * k_i[..., :, None]).sum(-2)  # S^T k: what the key currently reads
            error = v_i - old
            s = s + beta[:, :, i, None, None] * k_i[..., :, None] * error[..., None, :]
        outs.append((s * q_i[..., :, None]).sum(-2))
    return torch.stack(outs, dim=2), s


def _decay_to_later(alpha: Tensor) -> Tensor:
    """D[t, i] = product of alpha from i+1 through t, and 0 when i > t.

    The empty product (i == t) is 1. alpha is (b, h, t).
    """
    log_a = torch.log(alpha.clamp_min(1e-12))
    cumulative = torch.cumsum(log_a, dim=-1)
    decay = torch.exp(cumulative[..., :, None] - cumulative[..., None, :])
    t = alpha.shape[-1]
    index = torch.arange(t, device=alpha.device)
    return decay.masked_fill(index[None, :] > index[:, None], 0.0)


def parallel_scan(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | None,
    beta: Tensor | None,
    rule: Rule,
) -> tuple[Tensor, Tensor]:
    """Same recurrence as recurrent_scan, computed for the whole sequence at once.

    Starts from a zero state. Used for training and for reading a prompt, where the
    token-by-token loop is correct but slow. Decode still uses recurrent_scan.
    """
    b, h, t, _ = k.shape
    index = torch.arange(t, device=k.device)
    if rule in ("gated_linear", "gated_delta"):
        assert alpha is not None
        decay = _decay_to_later(alpha)
    else:
        decay = torch.ones(b, h, t, t, device=k.device, dtype=k.dtype)
        decay = decay.masked_fill(index[None, :] > index[:, None], 0.0)

    if rule in ("linear", "gated_linear"):
        weights = torch.einsum("bhtd,bhid->bhti", q, k) * decay
        out = weights @ v
        state = torch.einsum("bht,bhtd,bhtv->bhdv", decay[:, :, -1, :], k, v)
        return out, state

    assert beta is not None
    strict = index[None, :] < index[:, None]
    keys = torch.einsum("bhtd,bhid->bhti", k, k)
    lower = beta[..., :, None] * decay * keys * strict
    eye = torch.eye(t, device=k.device, dtype=k.dtype)
    updates = torch.linalg.solve_triangular(eye + lower, beta[..., None] * v, upper=False)
    weights = torch.einsum("bhtd,bhid->bhti", q, k) * decay
    out = weights @ updates
    state = torch.einsum("bht,bhtd,bhtv->bhdv", decay[:, :, -1, :], k, updates)
    return out, state


class LinearRecurrentMixer(SequenceMixer):
    """Projects x to q, k, v (and gates), runs the recurrence, and projects back."""

    kind: ClassVar[str] = "recurrent"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rule: Rule = "gated_delta",
        d_head: int | None = None,
        conv_width: int = 4,
    ) -> None:
        super().__init__(d_model)
        self.rule = rule
        self.n_heads = n_heads
        self.d_head = d_head or d_model // n_heads
        self.label = {
            "linear": "Linear attention",
            "gated_linear": "Gated linear attention",
            "delta": "DeltaNet",
            "gated_delta": "Gated DeltaNet",
        }[rule]
        inner = n_heads * self.d_head
        self.w_q = nn.Linear(d_model, inner, bias=False)
        self.w_k = nn.Linear(d_model, inner, bias=False)
        self.w_v = nn.Linear(d_model, inner, bias=False)
        self.conv_width = conv_width
        if conv_width > 1:
            # short depthwise causal convolution, as in the Gated DeltaNet paper
            self.conv = nn.Conv1d(3 * inner, 3 * inner, conv_width, groups=3 * inner, bias=False)
        if rule in ("delta", "gated_delta"):
            self.w_beta = nn.Linear(d_model, n_heads, bias=True)
        if rule in ("gated_linear", "gated_delta"):
            self.w_alpha = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.w_alpha.bias, 4.0)  # start by remembering almost everything
        self.w_o = nn.Linear(inner, d_model, bias=False)

    def _project(self, x: Tensor, history: Tensor | None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        qkv = torch.cat([self.w_q(x), self.w_k(x), self.w_v(x)], dim=-1)
        if self.conv_width > 1:
            past = (
                qkv.new_zeros(qkv.shape[0], self.conv_width - 1, qkv.shape[-1])
                if history is None
                else history
            )
            joined = torch.cat([past, qkv], dim=1)
            mixed = self.conv(joined.transpose(1, 2)).transpose(1, 2)
            qkv = F.silu(mixed[:, -x.shape[1] :])
            history_out = joined[:, -(self.conv_width - 1) :]
        else:
            qkv = F.silu(qkv)
            history_out = qkv[:, :0]
        q, k, v = qkv.chunk(3, dim=-1)
        return q, k, v, history_out

    def _heads(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

    def _prepare(
        self, x: Tensor, history: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor]:
        q, k, v, history_out = self._project(x, history)
        q, k, v = (self._heads(z) for z in (q, k, v))
        # unit-length keys and queries keep the delta-rule write stable
        q = F.normalize(q, dim=-1) / self.d_head**0.5
        k = F.normalize(k, dim=-1)
        alpha = torch.sigmoid(self.w_alpha(x)).transpose(1, 2) if hasattr(self, "w_alpha") else None
        beta = torch.sigmoid(self.w_beta(x)).transpose(1, 2) if hasattr(self, "w_beta") else None
        return q, k, v, alpha, beta, history_out

    def forward(self, x: Tensor) -> Tensor:
        q, k, v, alpha, beta, _ = self._prepare(x, None)
        out, _ = parallel_scan(q, k, v, alpha, beta, self.rule)
        b, _, t, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(b, t, -1))

    def empty_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Cache:
        state = RecurrentState(
            torch.zeros(batch, self.n_heads, self.d_head, self.d_head, device=device, dtype=dtype)
        )
        state.history = torch.zeros(  # type: ignore[attr-defined]
            batch, max(self.conv_width - 1, 0), 3 * self.n_heads * self.d_head,
            device=device, dtype=dtype,
        )
        return state

    def step(self, x_t: Tensor, cache: Cache) -> tuple[Tensor, Cache]:
        assert isinstance(cache, RecurrentState)
        history = getattr(cache, "history", None)
        q, k, v, alpha, beta, history_out = self._prepare(x_t[:, None], history)
        out, s = recurrent_scan(q, k, v, alpha, beta, self.rule, cache.state)
        new = RecurrentState(s)
        new.history = history_out  # type: ignore[attr-defined]
        b = x_t.shape[0]
        return self.w_o(out.transpose(1, 2).reshape(b, -1)), new


    def prefill(self, x: Tensor) -> tuple[Tensor, Cache]:
        """Read a whole prompt at once and return the same outputs and cache as step by step."""
        q, k, v, alpha, beta, history_out = self._prepare(x, None)
        out, state = parallel_scan(q, k, v, alpha, beta, self.rule)
        cache = RecurrentState(state)
        cache.history = history_out  # type: ignore[attr-defined]
        b, _, t, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(b, t, -1)), cache

    def state_bytes(self, dtype_bytes: int = 2) -> float:
        conv = max(self.conv_width - 1, 0) * 3 * self.n_heads * self.d_head
        return float((self.n_heads * self.d_head * self.d_head + conv) * dtype_bytes)

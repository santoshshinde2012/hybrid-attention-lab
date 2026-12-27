"""Small decoder-only language models built from the mixers, including the 3:1 hybrid."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .base import Cache, SequenceMixer
from .recurrent import LinearRecurrentMixer, Rule
from .softmax import MultiHeadLatentAttention, SoftmaxAttention


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2  # for GQA
    d_latent: int = 32  # for MLA
    d_state: int | None = None  # head size of recurrent mixers; default d_model // n_heads
    max_len: int = 1024
    mlp_ratio: int = 2


MixerFactory = Callable[[ModelConfig], SequenceMixer]


def mha(c: ModelConfig) -> SequenceMixer:
    return SoftmaxAttention(c.d_model, c.n_heads)


def gqa(c: ModelConfig) -> SequenceMixer:
    return SoftmaxAttention(c.d_model, c.n_heads, c.n_kv_heads)


def mla(c: ModelConfig) -> SequenceMixer:
    return MultiHeadLatentAttention(c.d_model, c.n_heads, c.d_latent)


def recurrent(rule: Rule) -> MixerFactory:
    def make(c: ModelConfig) -> SequenceMixer:
        return LinearRecurrentMixer(c.d_model, c.n_heads, rule, c.d_state)

    return make


MIXERS: dict[str, MixerFactory] = {
    "mha": mha,
    "gqa": gqa,
    "mla": mla,
    "linear": recurrent("linear"),
    "delta": recurrent("delta"),
    "gated_delta": recurrent("gated_delta"),
}

# Which mixer each layer uses. The 3:1 hybrid repeats: three Gated DeltaNet layers, one MLA layer.
STACKS: dict[str, tuple[str, ...]] = {
    "Softmax MHA": ("mha",),
    "GQA": ("gqa",),
    "MLA": ("mla",),
    "Linear attention": ("linear",),
    "Gated DeltaNet": ("gated_delta",),
    "3:1 Hybrid": ("gated_delta", "gated_delta", "gated_delta", "mla"),
}


class Block(nn.Module):
    def __init__(self, mixer: SequenceMixer, d_model: int, mlp_ratio: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.mixer = mixer
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


    def prefill(self, x: Tensor) -> tuple[Tensor, Cache]:
        mixed, cache = self.mixer.prefill(self.norm1(x))
        x = x + mixed
        return x + self.mlp(self.norm2(x)), cache

    def step(self, x: Tensor, cache: Cache) -> tuple[Tensor, Cache]:
        mixed, cache = self.mixer.step(self.norm1(x), cache)
        x = x + mixed
        return x + self.mlp(self.norm2(x)), cache


class SequenceModel(nn.Module):
    """Token embedding + learned positions + blocks + output head."""

    def __init__(self, config: ModelConfig, stack: Sequence[str]) -> None:
        super().__init__()
        self.config = config
        self.layer_kinds = [stack[i % len(stack)] for i in range(config.n_layers)]
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.position = nn.Embedding(config.max_len, config.d_model)
        self.blocks = nn.ModuleList(
            Block(MIXERS[k](config), config.d_model, config.mlp_ratio) for k in self.layer_kinds
        )
        self.norm = nn.RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, tokens: Tensor, offset: int = 0) -> Tensor:
        t = tokens.shape[1]
        pos = torch.arange(offset, offset + t, device=tokens.device)
        x = self.embed(tokens) + self.position(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


    def prefill(self, tokens: Tensor) -> tuple[Tensor, list[Cache]]:
        """Read a prompt in one pass per layer. Returns logits and the decode caches."""
        t = tokens.shape[1]
        pos = torch.arange(t, device=tokens.device)
        x = self.embed(tokens) + self.position(pos)
        caches: list[Cache] = []
        for block in self.blocks:
            x, cache = block.prefill(x)
            caches.append(cache)
        return self.head(self.norm(x)), caches

    def empty_caches(self, batch: int) -> list[Cache]:
        p = next(self.parameters())
        return [b.mixer.empty_cache(batch, p.device, p.dtype) for b in self.blocks]

    def step(self, token: Tensor, caches: list[Cache], position: int) -> tuple[Tensor, list[Cache]]:
        """token: (batch,) -> logits (batch, vocab), and updated caches."""
        pos = torch.tensor([position], device=token.device)
        x = self.embed(token) + self.position(pos)
        new = []
        for block, cache in zip(self.blocks, caches, strict=True):
            x, cache = block.step(x, cache)
            new.append(cache)
        return self.head(self.norm(x)), new

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def mixers(self) -> list[SequenceMixer]:
        return [b.mixer for b in self.blocks]


def build_model(name: str, config: ModelConfig) -> SequenceModel:
    return SequenceModel(config, STACKS[name])


def memory_bytes(model: SequenceModel, length: int, dtype_bytes: int = 2) -> float:
    """Decode memory for one sequence of `length` tokens: KV caches plus recurrent states."""
    total = 0.0
    for mixer in model.mixers():
        total += mixer.cache_bytes_per_token(dtype_bytes) * length + mixer.state_bytes(dtype_bytes)
    return total

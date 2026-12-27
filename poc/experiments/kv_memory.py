"""How decode memory grows from 1K to 1M tokens: KV caches against fixed recurrent states."""

from typing import Any

import torch

from ..attention import ModelConfig, build_model
from ..attention.base import KVCache, LatentCache
from ..attention.softmax import MultiHeadLatentAttention, SoftmaxAttention
from .base import Experiment

LENGTHS = (1024, 4096, 16384, 65536, 262144, 1048576)
MODELS = ("Softmax MHA", "GQA", "MLA", "Gated DeltaNet", "3:1 Hybrid")
MEASURED_LENGTHS = (1024, 4096, 16384)

# A 32-layer model shaped like a small open LLM (about 7-8B parameters with a 4096 width).
REFERENCE = {
    "layers": 32,
    "d_model": 4096,
    "n_heads": 32,
    "d_head": 128,
    "gqa_kv_heads": 8,
    "mla_latent": 512,
    "mla_rope_key": 64,
    "bytes": 2,  # FP16 / BF16
}


def reference_bytes(name: str, length: int) -> float:
    r = REFERENCE
    layers, dk, b = r["layers"], r["d_head"], r["bytes"]
    mha = layers * length * 2 * r["n_heads"] * dk * b
    gqa = layers * length * 2 * r["gqa_kv_heads"] * dk * b
    mla = layers * length * (r["mla_latent"] + r["mla_rope_key"]) * b
    gdn = layers * r["n_heads"] * dk * dk * b
    if name == "Softmax MHA":
        return float(mha)
    if name == "GQA":
        return float(gqa)
    if name == "MLA":
        return float(mla)
    if name == "Gated DeltaNet":
        return float(gdn)
    if name == "3:1 Hybrid":
        return float(gdn * 3 / 4 + mla / 4)
    raise ValueError(name)


def poc_config() -> ModelConfig:
    return ModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, max_len=16384)


def measured_cache_bytes(name: str, length: int) -> float:
    """Allocate the real decode cache of each layer for `length` tokens and count its bytes.

    Softmax caches are filled by one parallel pass over the prompt. A recurrent state has a
    fixed shape, so it is allocated and then updated by one decode step, which checks that
    the state does not grow. (Running the delta rule over 16K tokens only to learn the size
    of its state would take minutes.)
    """
    torch.manual_seed(0)
    model = build_model(name, poc_config()).eval()
    tokens = torch.randint(0, 64, (1, length))
    positions = torch.arange(length)
    x = model.embed(tokens) + model.position(positions)[None]
    total = 0
    with torch.no_grad():
        for block, mixer in zip(model.blocks, model.mixers(), strict=True):
            h = block.norm1(x)
            if mixer.kind == "softmax":
                cache = filled_softmax_cache(mixer, h)
            else:
                cache = mixer.empty_cache(1, h.device, h.dtype)
                before = cache.nbytes()
                _, cache = mixer.step(h[:, 0], cache)
                assert cache.nbytes() == before, "a recurrent state must not grow"
            total += cache.nbytes()
            history = getattr(cache, "history", None)
            if history is not None:
                total += history.numel() * history.element_size()
    return float(total)


def filled_softmax_cache(mixer: torch.nn.Module, prompt: torch.Tensor) -> KVCache | LatentCache:
    if isinstance(mixer, MultiHeadLatentAttention):
        return LatentCache(mixer.w_down(prompt))
    assert isinstance(mixer, SoftmaxAttention)
    k = mixer._split(mixer.w_k(prompt), mixer.n_kv_heads)
    v = mixer._split(mixer.w_v(prompt), mixer.n_kv_heads)
    return KVCache(k, v)


class KVMemory(Experiment):
    name = "02_kv_memory"

    def run(self) -> dict[str, Any]:
        analytical = [
            {"length": n, **{m: reference_bytes(m, n) for m in MODELS}} for n in LENGTHS
        ]
        cfg = poc_config()
        poc_formula = []
        for n in MEASURED_LENGTHS:
            row: dict[str, Any] = {"length": n}
            for m in MODELS:
                model = build_model(m, cfg)
                from ..attention import memory_bytes

                row[m] = memory_bytes(model, n, dtype_bytes=4)
            poc_formula.append(row)
        measured = []
        for n in MEASURED_LENGTHS:
            row = {"length": n}
            for m in MODELS:
                row[m] = measured_cache_bytes(m, n)
            measured.append(row)
        return {
            "reference_config": REFERENCE,
            "analytical": analytical,
            "poc_config": {
                "layers": cfg.n_layers,
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "gqa_kv_heads": cfg.n_kv_heads,
                "mla_latent": cfg.d_latent,
                "bytes": 4,
            },
            "poc_formula": poc_formula,
            "poc_measured": measured,
        }

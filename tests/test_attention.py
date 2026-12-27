"""Mathematical invariants of the sequence mixers."""

import pytest
import torch

from poc.attention import ModelConfig, build_model
from poc.attention.recurrent import parallel_scan, recurrent_scan
from poc.attention.softmax import MultiHeadLatentAttention

MODELS = ("Softmax MHA", "GQA", "MLA", "Linear attention", "Gated DeltaNet", "3:1 Hybrid")


def _config() -> ModelConfig:
    return ModelConfig(vocab_size=32, d_model=32, n_layers=4, n_heads=4, d_latent=16, max_len=64)


@pytest.mark.parametrize("name", MODELS)
def test_full_forward_matches_step_by_step_decode(name: str) -> None:
    torch.manual_seed(0)
    model = build_model(name, _config()).eval()
    tokens = torch.randint(0, 32, (2, 20))
    with torch.no_grad():
        full = model(tokens)
        caches = model.empty_caches(2)
        steps = []
        for t in range(tokens.shape[1]):
            logits, caches = model.step(tokens[:, t], caches, t)
            steps.append(logits)
        stepped = torch.stack(steps, dim=1)
        prefilled, _ = model.prefill(tokens)
    assert torch.allclose(full, stepped, atol=1e-4)
    assert torch.allclose(full, prefilled, atol=1e-4)


@pytest.mark.parametrize("name", MODELS)
def test_outputs_are_causal(name: str) -> None:
    torch.manual_seed(1)
    model = build_model(name, _config()).eval()
    tokens = torch.randint(0, 32, (1, 16))
    changed = tokens.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % 32
    with torch.no_grad():
        a = model(tokens)
        b = model(changed)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-4)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-4)


def test_absorbed_mla_matches_step() -> None:
    torch.manual_seed(2)
    mla = MultiHeadLatentAttention(32, 4, 16).eval()
    x = torch.randn(2, 12, 32)
    with torch.no_grad():
        cache = mla.empty_cache(2, x.device, x.dtype)
        absorbed = mla.empty_cache(2, x.device, x.dtype)
        for t in range(x.shape[1]):
            out, cache = mla.step(x[:, t], cache)
            out2, absorbed = mla.absorbed_step(x[:, t], absorbed)
            assert torch.allclose(out, out2, atol=1e-4)


@pytest.mark.parametrize("rule", ["linear", "gated_linear", "delta", "gated_delta"])
def test_parallel_scan_matches_recurrent_scan(rule: str) -> None:
    torch.manual_seed(3)
    q, k = torch.randn(2, 2, 15, 8), torch.randn(2, 2, 15, 8)
    v = torch.randn(2, 2, 15, 8)
    alpha = torch.rand(2, 2, 15) * 0.5 + 0.5
    beta = torch.rand(2, 2, 15)
    a, sa = recurrent_scan(q, k, v, alpha, beta, rule)  # type: ignore[arg-type]
    b, sb = parallel_scan(q, k, v, alpha, beta, rule)  # type: ignore[arg-type]
    assert torch.allclose(a, b, atol=1e-4)
    assert torch.allclose(sa, sb, atol=1e-4)


def test_qk_norm_is_present_on_softmax_mixers() -> None:
    for name in ("Softmax MHA", "GQA", "MLA", "3:1 Hybrid"):
        model = build_model(name, _config())
        softmax_mixers = [m for m in model.mixers() if m.kind == "softmax"]
        assert softmax_mixers
        for mixer in softmax_mixers:
            assert hasattr(mixer, "q_norm") and hasattr(mixer, "k_norm")


def test_recurrent_state_does_not_grow() -> None:
    model = build_model("Gated DeltaNet", _config()).eval()
    mixer = model.mixers()[0]
    cache = mixer.empty_cache(1, torch.device("cpu"), torch.float32)
    before = cache.nbytes()
    with torch.no_grad():
        for _ in range(30):
            _, cache = mixer.step(torch.randn(1, 32), cache)
    assert cache.nbytes() == before

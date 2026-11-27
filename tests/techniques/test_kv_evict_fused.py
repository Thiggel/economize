"""``kv_evict_fused``: prompt-time eviction whose compact pools the ``"economize"`` kernel decodes over.

The oracles are ``kv_evict`` with the same settings (the same compact pools under ``sdpa``) and the masked dense
reference of ``tests/kv_reference.py``. On CPU every pass falls back to ``sdpa``, so the tokens equal those of
``kv_evict``. On a GPU (``-m gpu``) the kernel reads ``kept + generated`` pool columns per head, which agrees with the
masked dense reference up to the summation order; the greedy tokens are equal, which the tests check together with
the path log.
"""

from __future__ import annotations

import pytest
import torch

import economize
from economize import DecodeConfig, JumpConfig
from economize.attention import install, kernel_usage
from economize.errors import ConfigError, IncompatibleTechniquesError
from economize.runtime import phase
from economize.techniques._kv.wrapper import held_bytes
from economize.techniques.kv_evict import KVEvictConfig
from economize.techniques.kv_evict_fused import FusedEvictionCache, FusedKVEvictConfig
from economize.techniques.kv_quant import FP8KVConfig, KIVIConfig
from helpers import VOCAB, make_tiny_model, perturb
from kv_reference import use_reference_eviction

SETTINGS = [
    {"method": "snapkv", "heavy": 4, "observation_window": 4},
    {"method": "h2o_prefill", "recent": 4, "heavy": 4},
    {"method": "pyramidkv", "heavy": 4, "observation_window": 4, "beta": 4},
]


def _prompts(device: str) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(5)
    return [torch.randint(3, VOCAB, (n,), generator=generator).to(device) for n in (31, 6, 19)]


def _greedy(
    attn: str, config: object, device: str, decoding: DecodeConfig, jump: bool = False, reference: bool = False
) -> list[list[int]]:
    configs = [config]
    if jump:
        configs.insert(0, JumpConfig(target_layer=2, source_layer=4))
    model = economize.apply(make_tiny_model(attn).to(device), *configs)
    if jump:
        perturb(model.techniques["jump"], 0.05)
    if reference:
        use_reference_eviction(model)
    out = [r.tokens.tolist() for r in model.decode_batch(_prompts(device), 16, decoding=decoding)]
    model.detach()
    return out


def test_needs_a_fused_attention_kernel() -> None:
    with pytest.raises(IncompatibleTechniquesError, match="fused attention kernel"):
        economize.apply(make_tiny_model("sdpa"), FusedKVEvictConfig(**SETTINGS[0]))


def test_needs_a_method_that_selects_once() -> None:
    for method in ("streaming", "h2o"):
        with pytest.raises(ConfigError, match="once"):
            FusedKVEvictConfig(method=method)


def test_is_exclusive_with_kivi_and_other_evictions() -> None:
    install()
    for other in (KIVIConfig(), KVEvictConfig(**SETTINGS[0])):
        with pytest.raises(IncompatibleTechniquesError):
            economize.apply(make_tiny_model("economize"), FusedKVEvictConfig(**SETTINGS[0]), other)
    assert economize.incompatibility(FusedKVEvictConfig(**SETTINGS[0]), FP8KVConfig()) is None


@torch.no_grad()
@pytest.mark.parametrize("settings", SETTINGS, ids=[s["method"] for s in SETTINGS])
def test_cpu_fallback_decodes_like_kv_evict(settings: dict) -> None:
    install()
    decoding = DecodeConfig(cycle_length=1)
    expected = _greedy("sdpa", KVEvictConfig(**settings), "cpu", decoding)
    assert _greedy("economize", FusedKVEvictConfig(**settings), "cpu", decoding) == expected


def _prefill(config: FusedKVEvictConfig | KVEvictConfig, prompt: torch.Tensor, reference: bool = False) -> object:
    model = economize.apply(make_tiny_model("economize"), config)
    if reference:
        use_reference_eviction(model, config.technique)
    cache = model.techniques[config.technique].wrap_cache(model.runner.new_cache(256))
    ctx = model.runner.context(cache, torch.arange(prompt.shape[1])[None], trusted=True)
    with phase("prefill"):
        model.runner.forward(prompt, ctx)
    return cache


@torch.no_grad()
def test_pools_hold_only_the_kept_prompt_entries() -> None:
    """After the prompt pass every head's pool holds its kept prompt entries alone (heavy + observation window),
    with the keys and values the masked dense reference holds at those slots, in fewer bytes."""
    install()
    prompt = _prompts("cpu")[0][None]
    settings = {**SETTINGS[0], "headroom": 8}
    cache = _prefill(FusedKVEvictConfig(**settings), prompt)
    reference = _prefill(FusedKVEvictConfig(**settings), prompt, reference=True)
    assert isinstance(cache, FusedEvictionCache)
    for layer in range(6):
        labels = cache.labels[layer]
        assert cache.fill[layer] == 8 and labels.shape[-1] == 64  # 8 kept + 8 headroom, aligned to 64 columns
        keys, values = reference.inner.read(layer)
        for h in range(labels.shape[1]):
            slots = labels[0, h, :8]
            assert torch.equal(slots.sort().values, cache.keep[layer][0, h, :31].nonzero().flatten())
            torch.testing.assert_close(cache.pool_keys[layer][0, h, :8], keys[0, h, slots], rtol=0, atol=1e-5)
            torch.testing.assert_close(cache.pool_values[layer][0, h, :8], values[0, h, slots], rtol=0, atol=1e-5)
    assert held_bytes(cache) < held_bytes(reference)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("settings", SETTINGS, ids=[s["method"] for s in SETTINGS])
@pytest.mark.parametrize("cycle", [1, 4])
@torch.no_grad()
def test_gpu_kernel_decodes_like_kv_evict(settings: dict, cycle: int) -> None:
    install()
    decoding = DecodeConfig(cycle_length=cycle)
    jump = cycle > 1
    masked = _greedy("sdpa", KVEvictConfig(**settings), "cuda", decoding, jump=jump, reference=True)
    assert _greedy("sdpa", KVEvictConfig(**settings), "cuda", decoding, jump=jump) == masked
    kernel_usage(reset=True)
    got = _greedy("economize", FusedKVEvictConfig(**settings), "cuda", decoding, jump=jump)
    assert got == masked
    paths = {row["path"] for row in kernel_usage(reset=True)}
    assert "kernel" in paths


@torch.no_grad()
def test_pyramidkv_compacts_a_budget_per_layer() -> None:
    """PyramidKV's per-layer budgets reach the pools: layer ``l`` of the 31-token prompt keeps ``8 - l`` heavy
    entries (``beta=4``: from 7 down to 2) plus the window of 4."""
    install()
    cache = _prefill(FusedKVEvictConfig(**SETTINGS[2]), _prompts("cpu")[0][None])
    kept = {layer: int((labels[0, 0] >= 0).sum()) for layer, labels in sorted(cache.labels.items())}
    assert kept == {layer: 7 - layer + 4 for layer in range(6)}

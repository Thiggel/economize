"""KV eviction (``kv_evict`` positional and score-based, ``kv_evict_fused``) and ``duo_attention`` over ``kv_fp8``.

The eviction caches store the layers they own in their own buffers, so they never pass those layers' writes to the
fp8 cache they wrap. They store the fp8 cache's entry codes instead (:class:`~economize.techniques._kv.EntryCodec`):
fp8 bytes plus, under ``scale="token"``, each entry's fp32 scale. The tests check that the combination applies, that
the owned buffers hold the fp8 size, and that the logits equal those of the masked dense reference of
``tests/kv_reference.py`` over the same fp8 cache (eviction and the fp8 round trip, each as the other tests check it).
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

import economize
from economize.attention import install
from economize.errors import ConfigError
from economize.runtime import phase
from economize.techniques._kv.wrapper import held_bytes
from economize.techniques.duo_attention import DuoAttentionConfig
from economize.techniques.kv_evict import KVEvictConfig
from economize.techniques.kv_evict_fused import FusedKVEvictConfig
from economize.techniques.kv_quant import FP8KVConfig
from economize.techniques.kv_quant.fp8 import FP8Cache, FP8EntryCodec
from helpers import VOCAB, make_tiny_model
from kv_reference import use_reference_eviction

PREFIX, TOTAL = 16, 48
#: Head width and bytes per element of the tiny model (fp32).
DIM, ELEMENT = 16, 4
STREAMING = dict(recent=8, sinks=3, headroom=8)
SCORED = [
    dict(method="h2o", recent=4, heavy=4, sinks=None, headroom=8),
    dict(method="snapkv", heavy=4, observation_window=4, sinks=None, headroom=8),
    dict(method="pyramidkv", heavy=4, observation_window=4, beta=4, sinks=None, headroom=8),
]
FUSED = [
    dict(method="snapkv", heavy=4, observation_window=4),
    dict(method="h2o_prefill", recent=4, heavy=4),
]
#: DuoAttention gates of the tiny model (6 layers, 2 KV heads): mixed, all-streaming and all-retrieval layers.
DUO = dict(pattern=((0.9, 0.1), (0.2, 0.8), (0.6, 0.7), (0.3, 0.4), (0.95, 0.05), (0.15, 0.85)), sparsity=None,
           threshold=0.5, sinks=3, recent=8, headroom=4)
SCALES = ["none", "token", "tensor"]


def _sequence(seed: int = 3) -> torch.Tensor:
    return torch.randint(0, VOCAB, (1, TOTAL), generator=torch.Generator().manual_seed(seed))


def _prompts() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(1, VOCAB, (n,), generator=generator) for n in (12, 7, 20)]


def _calibration() -> torch.Tensor:
    return torch.randint(0, VOCAB, (8, 32), generator=torch.Generator().manual_seed(0))


def _model(config: Any, scale: str | None, attn: str = "sdpa", reference: bool = False,
           dtype: torch.dtype = torch.float32) -> economize.EfficientModel:
    """The tiny model in ``dtype`` with ``config`` and, unless ``scale`` is ``None``, ``kv_fp8`` at that scale."""
    configs = [config] if scale is None else [config, FP8KVConfig(scale=scale)]
    calibration = _calibration() if scale == "tensor" else None
    model = economize.apply(make_tiny_model(attn=attn).to(dtype), *configs, calibration=calibration)
    if reference:
        use_reference_eviction(model, config.technique)
    return model


def _cache(model: economize.EfficientModel, name: str, slots: int = 256) -> Any:
    """A generation's cache: the fp8 cache (if any) inside the eviction cache, as the decoder builds it."""
    cache = model.runner.new_cache(slots)
    if "kv_fp8" in model.techniques:
        cache = model.techniques["kv_fp8"].wrap_cache(cache)
    return model.techniques[name].wrap_cache(cache)


def _teacher_forced(model: economize.EfficientModel, name: str, seq: torch.Tensor) -> tuple[torch.Tensor, Any]:
    """Logits of ``seq`` from a prefill of :data:`PREFIX` tokens and single-token decode steps, and the cache."""
    runner = model.runner
    cache = _cache(model, name)
    ctx = runner.context(cache, torch.arange(PREFIX)[None], trusted=True)
    with phase("prefill"):
        out = [runner.logits(runner.forward(seq[:, :PREFIX], ctx).final)[0]]
    for t in range(PREFIX, seq.shape[1]):
        ctx = runner.context(cache, torch.tensor([[t]]), trusted=True)
        with phase("decode"):
            out.append(runner.logits(runner.forward(seq[:, t : t + 1], ctx).final)[0])
    return torch.cat(out).float(), cache


def _owned(cache: Any) -> dict[int, torch.Tensor]:
    """The key buffers the eviction cache owns, per layer (ring, pool or streaming-head store)."""
    if hasattr(cache, "pool_keys"):
        return dict(cache.pool_keys)
    return dict(cache._store.keys)


def _width(scale: str) -> int:
    return DIM + 4 if scale == "token" else DIM


# ---- (a) the combination applies ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "config",
    [KVEvictConfig(**STREAMING), *(KVEvictConfig(**c) for c in SCORED), DuoAttentionConfig(**DUO)],
    ids=["streaming", *(c["method"] for c in SCORED), "duo"],
)
@pytest.mark.parametrize("scale", SCALES)
def test_eviction_wraps_the_fp8_cache_and_stores_its_codes(config: Any, scale: str) -> None:
    """Both techniques attach (no incompatibility), the eviction cache wraps the fp8 cache and stores its layers with
    the fp8 entry codec, in ``uint8`` buffers of the fp8 width (plus the scale bytes under ``scale="token"``)."""
    assert economize.incompatibility(config, FP8KVConfig(scale=scale)) is None
    model = _model(config, scale)
    _, cache = _teacher_forced(model, config.technique, _sequence())
    assert isinstance(cache.inner, FP8Cache)
    assert isinstance(cache.codec, FP8EntryCodec)
    owned = _owned(cache)
    assert owned
    for keys in owned.values():
        assert keys.dtype == torch.uint8 and keys.shape[-1] == _width(scale)
    model.detach()


@pytest.mark.parametrize("settings", FUSED, ids=[s["method"] for s in FUSED])
def test_fused_eviction_wraps_the_fp8_cache(settings: dict) -> None:
    install()
    config = FusedKVEvictConfig(**settings)
    assert economize.incompatibility(config, FP8KVConfig()) is None
    model = _model(config, "token", attn="economize")
    _, cache = _teacher_forced(model, config.technique, _sequence())
    assert isinstance(cache.inner, FP8Cache) and isinstance(cache.codec, FP8EntryCodec)
    assert all(keys.dtype == torch.uint8 and keys.shape[-1] == DIM + 4 for keys in cache.pool_keys.values())
    model.detach()


def test_a_draft_only_fp8_cache_cannot_hold_the_evicted_layers() -> None:
    """An fp8 cache that quantizes only the draft passes (``draft_only``) provides no codec, since its exact passes
    read unquantized entries, and an eviction cache over it refuses to be built."""
    model = _model(KVEvictConfig(**STREAMING), "token")
    inner = model.techniques["kv_fp8"].wrap_cache(model.runner.new_cache(64))
    inner.draft_only = True
    assert inner.entry_codec() is None
    with pytest.raises(ConfigError, match="entry by entry"):
        model.techniques["kv_evict"].wrap_cache(inner)
    model.detach()


# ---- (b) stored bytes are the fp8 size ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "config",
    [KVEvictConfig(**STREAMING), KVEvictConfig(**SCORED[1]), DuoAttentionConfig(**DUO)],
    ids=["streaming", "snapkv", "duo"],
)
@pytest.mark.parametrize("scale", ["none", "token"])
def test_kept_entries_take_the_fp8_bytes(config: Any, scale: str) -> None:
    """The bytes the eviction reports for its kept entries are those of the eviction alone scaled by the fp8 entry
    size (``D`` or ``D + 4`` bytes instead of ``4 D``), and the cache holds fewer bytes."""
    stats, held = [], []
    for fp8 in (None, scale):
        model = _model(config, fp8)
        _, cache = _teacher_forced(model, config.technique, _sequence())
        held.append(held_bytes(cache))
        model.detach()
        model = _model(config, fp8)
        model.decode_batch(_prompts(), [24, 17, 30])
        stats.append(model.techniques[config.technique].kv_stats())
        model.detach()
    ratio = _width(scale) / (DIM * ELEMENT)
    assert stats[1]["kv_bytes"] == pytest.approx(stats[0]["kv_bytes"] * ratio)
    assert stats[1]["kv_bytes_full"] == stats[0]["kv_bytes_full"]
    assert stats[1]["kv_bytes_allocated_batch"] < stats[0]["kv_bytes_allocated_batch"]
    assert stats[1]["kv_bytes_simulated"] == 0.0
    assert held[1] < held[0]


# ---- (c) logits of the masked reference over the fp8 cache ----------------------------------------------------------
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize(
    "config",
    [KVEvictConfig(**STREAMING), *(KVEvictConfig(**c) for c in SCORED), DuoAttentionConfig(**DUO)],
    ids=["streaming", *(c["method"] for c in SCORED), "duo"],
)
@pytest.mark.parametrize("scale", SCALES)
def test_logits_match_the_masked_reference_over_fp8(attn: str, config: Any, scale: str) -> None:
    """Teacher-forced logits equal those of the dense masked reference over the fp8 cache, within the tolerance of
    the fp8 tests; the reference over fp8 differs from the reference alone (the round trip is applied).

    The model runs in float64. In float32 the compact buffers and the masked dense cache reduce over different
    numbers of entries, so the states written to the cache differ by float32 rounding (the noise the other eviction
    tests allow); fp8 rounding is discontinuous, and an entry that sits on a rounding boundary then decodes one fp8
    step apart, which moves the logits by up to about 1e-3. In float64 the SDPA path agrees to rounding for any
    sequence. ``transformers``' eager attention takes its softmax in float32 even then, so the sequence is fixed
    (seed 5, on which no entry of these configurations sits on a boundary).
    """
    seq = _sequence(5)
    wide = dict(attn=attn, dtype=torch.float64)
    logits, _ = _teacher_forced(_model(config, scale, **wide), config.technique, seq)
    expected, _ = _teacher_forced(_model(config, scale, reference=True, **wide), config.technique, seq)
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=0)
    unquantized, _ = _teacher_forced(_model(config, None, reference=True, **wide), config.technique, seq)
    assert (logits - unquantized).abs().max() > 1e-4


@pytest.mark.parametrize(
    "config",
    [KVEvictConfig(**STREAMING), KVEvictConfig(**SCORED[0]), DuoAttentionConfig(**DUO)],
    ids=["streaming", "h2o", "duo"],
)
def test_greedy_decoding_matches_the_masked_reference_over_fp8(config: Any) -> None:
    """Batched greedy decoding (rows of different lengths, a ring that wraps) gives the reference's tokens."""
    tokens = []
    for reference in (False, True):
        model = _model(config, "token", reference=reference)
        tokens.append([r.tokens.tolist() for r in model.decode_batch(_prompts(), [24, 17, 30])])
        model.detach()
    assert tokens[0] == tokens[1]


@torch.no_grad()
@pytest.mark.parametrize("settings", FUSED, ids=[s["method"] for s in FUSED])
def test_fused_eviction_over_fp8_decodes_like_kv_evict_over_fp8(settings: dict) -> None:
    """The fused eviction's CPU path over fp8 gives the tokens of ``kv_evict`` over fp8 and of the reference."""
    install()
    out = []
    for config, attn, reference in (
        (FusedKVEvictConfig(**settings), "economize", False),
        (KVEvictConfig(**settings), "sdpa", False),
        (KVEvictConfig(**settings), "sdpa", True),
    ):
        model = _model(config, "token", attn=attn, reference=reference)
        out.append([r.tokens.tolist() for r in model.decode_batch(_prompts(), 16)])
        model.detach()
    assert out[0] == out[1] == out[2]

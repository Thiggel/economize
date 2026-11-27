"""Compact storage of KV eviction decodes like the masked reference of the tests (every entry in the dense cache,
evicted ones hidden from attention) and frees the evicted entries: positional methods keep the sinks and a ring of
recent entries in owned buffers, score-based methods a pool of the kept entries per KV head."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import economize
from economize import DecodeConfig
from economize.attention import install
from economize.errors import ConfigError, IncompatibleTechniquesError
from economize.runtime import phase
from economize.techniques._kv import innermost
from economize.techniques._kv.wrapper import held_bytes
from economize.techniques.kv_evict import (
    EVICTION_STORAGES,
    CompactEvictionCache,
    CompactWindowCache,
    KVEvictConfig,
    KVEvictTechnique,
    WindowEvictionCache,
)
from economize.techniques.kv_quant import KIVIConfig
from economize.techniques.quest import QuestConfig
from helpers import VOCAB, make_tiny_model
from kv_reference import use_reference_eviction

LENGTHS = [24, 17, 30]
#: A ring that wraps several times within the prompts and generations above.
SMALL = dict(recent=8, sinks=3, headroom=8)
TREE = dict(cycle_length=4, draft_policy="dynamic_tree",
            draft_policy_options={"depth": 3, "topk": 2, "total_tokens": 6})


def _prompts() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(1, VOCAB, (n,), generator=generator) for n in (12, 7, 20)]


def _identity_jump(base: torch.nn.Module, config: KVEvictConfig, cycle_length: int) -> economize.EfficientModel:
    jump = economize.JumpConfig(target_layer=0, source_layer=0, adaptation="frozen", lora_rank=2)
    model = economize.apply(base, jump, config, decoding=DecodeConfig(cycle_length=cycle_length))
    for name, parameter in model.techniques["jump"].predictor.named_parameters():
        if name != "out_gain":
            parameter.zero_()
    return model


def _model(attn: str, cycle_length: int, reference: bool = False, **config: Any) -> economize.EfficientModel:
    base = SMALL if config.get("method", "streaming") == "streaming" else {"headroom": SMALL["headroom"]}
    evict = KVEvictConfig(**{**base, **config})
    base = make_tiny_model(attn=attn)
    model = economize.apply(base, evict) if cycle_length == 1 else _identity_jump(base, evict, cycle_length)
    if reference:
        use_reference_eviction(model)
    return model


def _decode(model: economize.EfficientModel, decoding: DecodeConfig | None = None) -> list[list[int]]:
    prompts = _prompts()
    batched = [r.tokens.tolist() for r in model.decode_batch(prompts, LENGTHS, decoding=decoding)]
    single = model.decode(prompts[2], LENGTHS[2], decoding=decoding).tokens.tolist()
    assert single == batched[2]
    return batched


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize("cycle_length", [1, 4])
@pytest.mark.parametrize("headroom", [8, 64])
def test_compact_decodes_like_masked(attn: str, cycle_length: int, headroom: int) -> None:
    """Greedy tokens and byte counts match the masked reference for plain decoding and lossless drafting
    (verification, rollback, rows finishing at different lengths), with a ring that wraps."""
    compact = _model(attn, cycle_length, headroom=headroom)
    assert compact.techniques["kv_evict"].storage == "compact"
    tokens = _decode(compact)
    stats = [compact.techniques["kv_evict"].kv_stats(row) for row in range(3)]
    masked = _model(attn, cycle_length, reference=True, headroom=headroom)
    assert tokens == _decode(masked)
    reference = [masked.techniques["kv_evict"].kv_stats(row) for row in range(3)]
    measured = ("kv_bytes_allocated_batch",)
    assert [_without(row, measured) for row in stats] == [_without(row, measured) for row in reference]
    assert stats[0]["kv_bytes_simulated"] == 0.0
    if headroom == 8:  # with headroom 64 the ring outgrows these short sequences and holds more than the dense cache
        assert stats[0]["kv_bytes_allocated_batch"] < reference[0]["kv_bytes_allocated_batch"]


def _without(stats: dict[str, float], keys: tuple[str, ...]) -> dict[str, float]:
    return {key: value for key, value in stats.items() if key not in keys}


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_compact_trees_decode_like_masked(attn: str) -> None:
    """Dynamic trees gather the accepted path into place inside the ring."""
    decoding = DecodeConfig(**TREE)
    compact, masked = (_model(attn, 4, reference=reference) for reference in (False, True))
    assert _decode(compact, decoding) == _decode(masked, decoding)


@pytest.mark.parametrize("chunk", [5, 10])
def test_compact_chunked_prefill_decodes_like_masked(chunk: int) -> None:
    """A chunked prompt is one exact pass: chunks within the headroom write into the ring, longer ones take the
    eager route (concatenate, then keep the window). A prompt longer than the ring raises."""
    decoding = DecodeConfig(cycle_length=1, prefill_chunk=chunk)
    prompts = [torch.randint(1, VOCAB, (37,), generator=torch.Generator().manual_seed(seed)) for seed in (0, 1)]
    tokens = []
    for reference in (False, True):
        model = _model("eager", 1, reference=reference, recent=32)
        tokens.append([r.tokens.tolist() for r in model.decode_batch(prompts, [20, 13], decoding=decoding)])
    assert tokens[0] == tokens[1]
    with pytest.raises(ConfigError, match="headroom"):
        _model("eager", 1).decode_batch(prompts, [20, 13], decoding=decoding)


def test_compact_owns_the_window_and_frees_the_rest() -> None:
    """The inner cache allocates no buffer for the covered layers; the owned buffers hold sinks + ring + trash."""
    model = _model("sdpa", 1)
    cache = model.techniques["kv_evict"].wrap_cache(model.runner.new_cache(64))
    assert isinstance(cache, CompactWindowCache) and isinstance(cache, WindowEvictionCache)
    seq = torch.randint(1, VOCAB, (1, 40), generator=torch.Generator().manual_seed(0))
    for t in range(seq.shape[1]):
        ctx = model.runner.context(cache, torch.tensor([[t]]), trusted=True)
        with phase("decode"):
            model.runner.forward(seq[:, t : t + 1], ctx)
    assert not innermost(cache).keys
    physical = SMALL["sinks"] + SMALL["recent"] + SMALL["headroom"] + 1
    assert cache.physical_slots == physical
    assert all(buffer.shape[-2] == cache.num_slots for buffer in cache.owned_buffers().values())  # logical stand-ins
    assert all(buffer.shape[-2] == physical for buffer in cache._store.keys.values())


def test_only_the_compact_storage_is_registered() -> None:
    assert EVICTION_STORAGES.names() == ["compact"]
    assert KVEvictTechnique.simulation_for(KVEvictConfig()) is None
    assert KVEvictTechnique.simulation_for(KVEvictConfig(method="h2o", heavy=4)) is None
    for storage in ("masked", "dense"):
        with pytest.raises(ConfigError, match="one of"):
            KVEvictConfig(storage=storage)


@pytest.mark.parametrize(
    ("other", "attn"),
    [(KIVIConfig(), "sdpa"), (QuestConfig(page_size=16, token_budget=32), "economize")],
)
def test_compact_refuses_another_kv_technique(other: Any, attn: str) -> None:
    """Eviction owns the buffers of the layers it stores, so it refuses every KV-cache technique that provides no
    entry codec (``kv_fp8`` provides one, see ``test_kv_evict_fp8.py``)."""
    install()
    with pytest.raises((ConfigError, IncompatibleTechniquesError), match="kv_evict"):
        economize.apply(make_tiny_model(attn=attn), other, KVEvictConfig(recent=8))


def test_a_pass_beyond_the_headroom_raises() -> None:
    """A verify pass wider than the headroom would overwrite entries it still attends to."""
    model = _model("sdpa", 6, headroom=2)
    with pytest.raises(ConfigError, match="headroom"):
        model.decode(_prompts()[2], 20)


# ---- score-based methods: a pool of the kept entries per KV head ----
SCORED = [
    dict(method="h2o", recent=4, heavy=4, sinks=None),
    dict(method="h2o", recent=2, heavy=0, sinks=None),
    dict(method="h2o_prefill", recent=4, heavy=4, sinks=None),
    dict(method="snapkv", heavy=4, observation_window=4, sinks=None),
    dict(method="pyramidkv", heavy=4, observation_window=4, beta=4, sinks=None),
]


def _scored_id(config: dict) -> str:
    return "-".join(str(config[key]) for key in ("method", "heavy"))


def _teacher_forced(model: economize.EfficientModel, seq: torch.Tensor, prefix: int = 16) -> tuple[torch.Tensor, Any]:
    runner = model.runner
    cache = model.techniques["kv_evict"].wrap_cache(runner.new_cache(256))
    ctx = runner.context(cache, torch.arange(prefix)[None], trusted=True)
    with phase("prefill"):
        out = [runner.logits(runner.forward(seq[:, :prefix], ctx).final)[0]]
    for t in range(prefix, seq.shape[1]):
        ctx = runner.context(cache, torch.tensor([[t]]), trusted=True)
        with phase("decode"):
            out.append(runner.logits(runner.forward(seq[:, t : t + 1], ctx).final)[0])
    return torch.cat(out).float(), cache


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize("config", SCORED, ids=_scored_id)
def test_scored_compact_matches_masked_logits_and_frees_memory(attn: str, config: dict) -> None:
    """Teacher-forced logits, keep masks and modelled bytes equal the reference's up to fp noise, while the pools hold
    only the kept entries (the reference holds every entry)."""
    seq = torch.randint(1, VOCAB, (1, 48), generator=torch.Generator().manual_seed(0))
    compact = _model(attn, 1, **config)
    logits, cache = _teacher_forced(compact, seq)
    assert isinstance(cache, CompactEvictionCache) and cache.evicted
    masked = _model(attn, 1, reference=True, **config)
    expected, reference = _teacher_forced(masked, seq)
    torch.testing.assert_close(logits, expected, rtol=0, atol=1e-4)
    for layer in range(6):
        assert torch.equal(cache.kept(layer), reference.kept(layer))
    stats, ref_stats = compact.techniques["kv_evict"].kv_stats(), masked.techniques["kv_evict"].kv_stats()
    assert _without(stats, ("kv_bytes_allocated_batch",)) == _without(ref_stats, ("kv_bytes_allocated_batch",))
    assert not innermost(cache).keys  # the inner cache allocates none of the covered layers
    kept = max(int(cache.keep[layer].sum(-1).amax()) for layer in range(6))
    assert all(labels.shape[-1] <= kept + 16 + 64 for labels in cache.labels.values())
    assert held_bytes(cache) < held_bytes(reference)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize("cycle_length", [1, 4])
@pytest.mark.parametrize("config", SCORED, ids=_scored_id)
def test_scored_compact_decodes_like_masked(attn: str, cycle_length: int, config: dict) -> None:
    """Greedy tokens of batched rows of different lengths, with and without lossless drafting (verification,
    rollback, the rows of a batch selected one by one), match the reference."""
    compact = _model(attn, cycle_length, **config)
    masked = _model(attn, cycle_length, reference=True, **config)
    assert _decode(compact) == _decode(masked)
    assert compact.techniques["kv_evict"].kv_stats()["kv_compression"] > 1.0


@pytest.mark.parametrize("config", SCORED[::2], ids=_scored_id)
def test_scored_compact_trees_decode_like_masked(config: dict) -> None:
    decoding = DecodeConfig(**TREE)
    compact, masked = (_model("eager", 4, reference=reference, **config) for reference in (False, True))
    assert _decode(compact, decoding) == _decode(masked, decoding)


@pytest.mark.parametrize("chunk", [5, 16])
@pytest.mark.parametrize("config", SCORED[2:], ids=_scored_id)
def test_scored_compact_chunked_prefill_decodes_like_masked(chunk: int, config: dict) -> None:
    decoding = DecodeConfig(cycle_length=1, prefill_chunk=chunk)
    prompts = [torch.randint(1, VOCAB, (37,), generator=torch.Generator().manual_seed(seed)) for seed in (0, 1)]
    tokens = []
    for reference in (False, True):
        model = _model("eager", 1, reference=reference, **config)
        tokens.append([r.tokens.tolist() for r in model.decode_batch(prompts, [20, 13], decoding=decoding)])
    assert tokens[0] == tokens[1]


def test_scored_compact_shrinks_the_pool_after_prompt_compression() -> None:
    """SnapKV keeps heavy + window prompt entries: the boundary after the prompt reallocates the pools."""
    model = _model("sdpa", 1, method="snapkv", heavy=4, observation_window=4, sinks=None, headroom=8)
    prompt = torch.randint(1, VOCAB, (1, 200), generator=torch.Generator().manual_seed(0))
    cache = model.techniques["kv_evict"].wrap_cache(model.runner.new_cache(256))
    ctx = model.runner.context(cache, torch.arange(200)[None], trusted=True)
    with phase("prefill"):
        model.runner.forward(prompt, ctx)
    assert all(labels.shape[-1] == 64 for labels in cache.labels.values())  # 8 kept + 8 headroom, aligned to 64
    assert all(int(cache.fill[layer]) == 8 for layer in cache.fill)

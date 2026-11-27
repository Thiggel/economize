"""Measured KV memory (``kv_bytes_allocated_batch``): the bytes of the tensor storages the cache really holds, next to
the modelled ``kv_bytes``. Every built-in KV storage saves memory for real, so it measures less than the dense cache of
the same generation (the in-place references of ``kv_reference`` keep the dense buffers and measure that)."""

from __future__ import annotations

import pytest
import torch

import economize
from economize.core.config import TechniqueConfig
from economize.runtime import StaticKVCache
from economize.techniques._kv import held_bytes
from economize.techniques.kv_evict import KVEvictConfig
from economize.techniques.kv_quant import FP8KVConfig, KIVIConfig
from helpers import VOCAB, make_tiny_model
from kv_reference import use_reference_kivi

LENGTHS = [40, 33]
#: Score-based pools come in 64-column blocks with an int64 label per column, so they save only on longer caches.
LONG = [240, 220]
#: SnapKV evicts only prompt entries, and its pool holds the whole prompt during the prompt pass.
PROMPT = (120, 128)
KIVI = dict(bits=2, group_size=4, residual_length=8)
EVICT = dict(recent=8, sinks=3, headroom=8)


def _prompts(sizes: tuple[int, ...] = (12, 20)) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(1, VOCAB, (n,), generator=generator) for n in sizes]


def _stats(
    config: TechniqueConfig, reference: bool = False, lengths: list[int] = LENGTHS, prompts: tuple[int, ...] = (12, 20)
) -> dict[str, float]:
    model = economize.apply(make_tiny_model(), config)
    if reference:
        use_reference_kivi(model)
    model.decode_batch(_prompts(prompts), lengths)
    technique = model.techniques[config.technique]
    assert technique.simulation() is None
    return technique.kv_stats()


def _dense(lengths: list[int] = LENGTHS, prompts: tuple[int, ...] = (12, 20)) -> int:
    """Measured bytes of the plain cache of the same generation: the in-place KIVI reference keeps no side state."""
    return int(_stats(KIVIConfig(**KIVI), True, lengths, prompts)["kv_bytes_allocated_batch"])


def test_held_bytes_counts_each_storage_once() -> None:
    cache = StaticKVCache.__new__(StaticKVCache)
    shared = torch.zeros(4, 8)
    cache.__dict__.update(a=shared, b=[shared, shared[1:]], c={"x": torch.zeros(3, dtype=torch.float64)})
    assert held_bytes(cache) == 4 * 8 * 4 + 3 * 8


def test_a_packed_ring_as_long_as_the_cache_measures_above_dense() -> None:
    """The measured value exposes what the model hides: with the default headroom the packed KIVI ring spans this
    whole short cache, so the codes come on top of full-precision buffers of the dense size."""
    stats = _stats(KIVIConfig(storage="packed", **KIVI))
    assert stats["kv_bytes"] < stats["kv_bytes_full"]
    assert stats["kv_bytes_allocated_batch"] > _dense()


@pytest.mark.parametrize(
    ("config", "lengths", "prompts"),
    [
        (KIVIConfig(storage="packed", headroom=8, **KIVI), LENGTHS, (12, 20)),  # the default ring (R + 256) is longer
        (FP8KVConfig(), LENGTHS, (12, 20)),
        (KVEvictConfig(storage="compact", **EVICT), LENGTHS, (12, 20)),
        (KVEvictConfig(method="h2o", heavy=4, **EVICT), LONG, (12, 20)),
        (KVEvictConfig(method="snapkv", sinks=3, heavy=4, observation_window=4, headroom=8), [100, 90], PROMPT),
    ],
    ids=["kivi-packed", "fp8", "evict-window", "evict-h2o", "evict-snapkv"],
)
def test_every_storage_measures_below_the_dense_cache(
    config: TechniqueConfig, lengths: list[int], prompts: tuple[int, ...]
) -> None:
    dense = _dense(lengths, prompts)
    stats = _stats(config, lengths=lengths, prompts=prompts)
    assert stats["kv_bytes_simulated"] == 0.0
    assert stats["kv_bytes"] < stats["kv_bytes_full"]
    assert stats["kv_bytes_allocated_batch"] < dense

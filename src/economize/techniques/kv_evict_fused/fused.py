"""``kv_evict_fused``: one-shot prompt eviction whose compact pools a fused decode kernel attends over."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from ...attention.registry import ATTENTION_KERNELS
from ...core.metadata import Exclusion, Family, Saving, TechniqueInfo
from ...core.technique import register_technique
from ...errors import ConfigError, IncompatibleTechniquesError
from ...runtime import KVCache
from .._kv import CacheWrapper
from ..kv_evict.compact_scored import CompactEvictionCache
from ..kv_evict.policies import EVICTION_METHODS
from ..kv_evict.technique import KVEvictConfig, KVEvictTechnique

if TYPE_CHECKING:
    from ...arch import ArchAdapter

__all__ = ["FusedEvictionCache", "FusedKVEvictConfig", "FusedKVEvictTechnique"]


def _implementation(adapter: ArchAdapter) -> str:
    return str(getattr(adapter.config, "_attn_implementation", None) or "eager")


@dataclass(frozen=True)
class FusedKVEvictConfig(KVEvictConfig):
    """KV eviction at prefill (``"snapkv"``, ``"pyramidkv"`` or ``"h2o_prefill"``) on a registered fused attention
    kernel such as ``"economize"``.

    The fields are those of :class:`~economize.techniques.kv_evict.KVEvictConfig`; ``method`` must name a method
    that selects once (:attr:`~economize.techniques.kv_evict.EvictionMethod.selects_once`), and the storage is
    always the compact pools of :class:`~economize.techniques.kv_evict.CompactEvictionCache`.
    """

    technique: ClassVar[str] = "kv_evict_fused"
    registered_storage: ClassVar[bool] = False
    method: str = "snapkv"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not EVICTION_METHODS.get(self.method).selects_once:
            once = [name for name in EVICTION_METHODS.names() if EVICTION_METHODS.get(name).selects_once]
            raise ConfigError(
                f"kv_evict_fused compacts a selection made once after the prompt, method {self.method!r} keeps "
                f"evicting while decoding; use one of {once} or kv_evict"
            )

    def validate(self, adapter: ArchAdapter) -> None:
        super().validate(adapter)
        implementation = _implementation(adapter)
        if implementation not in ATTENTION_KERNELS:
            fused = list(ATTENTION_KERNELS.names())
            raise IncompatibleTechniquesError(
                f"kv_evict_fused decodes on a fused attention kernel, the model runs {implementation!r}; load it "
                f"with attn_implementation in {fused} (after economize.attention.install()) or use kv_evict"
            )


class FusedEvictionCache(CompactEvictionCache):
    """The compact pools of :class:`~economize.techniques.kv_evict.CompactEvictionCache` for a one-shot selection.

    After the prompt pass every covered layer holds, per row and KV head, only the kept prompt entries followed by
    the generated ones (the boundary after the prompt reallocates the pools to that size), so the decode kernel reads
    ``kept + generated`` keys per head under a per-head mask, and the evicted prompt entries free their memory.
    """


@register_technique
class FusedKVEvictTechnique(KVEvictTechnique):
    """One-shot KV eviction decoded on a fused kernel over compact pools (see :class:`FusedKVEvictConfig`)."""

    name: ClassVar[str] = FusedKVEvictConfig.technique
    config_class: ClassVar[type[FusedKVEvictConfig]] = FusedKVEvictConfig
    info = TechniqueInfo(
        family=Family.KV_EVICTION,
        saves=Saving.KV_MEMORY | Saving.LATENCY,
        lossless=False,
        excludes=(
            Exclusion(Family.KV_QUANTIZATION, "both store the cache's layers in buffers they own"),
            Exclusion(Family.SPARSE_DECODE, "the sparse reads index the logical slots, which eviction compacts"),
        ),
    )
    config: FusedKVEvictConfig

    def make_wrapper(self, cache: KVCache) -> CacheWrapper:
        if isinstance(cache, CacheWrapper):  # attach() refuses every recipe that gets here
            raise ConfigError(f"{self.name}: another wrapper ({type(cache).__name__}) owns the cache buffers")
        return FusedEvictionCache(cache, self)

    def describe(self) -> dict[str, object]:
        return {**super().describe(), "compacted": True}

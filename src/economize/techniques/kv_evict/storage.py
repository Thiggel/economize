"""How an eviction cache stores the entries it keeps (:data:`EVICTION_STORAGES`).

``"compact"``, the only storage registered here, keeps nothing but the entries a method keeps: positional methods
the sinks and a ring of the recent entries of every covered layer (:class:`~.compact.CompactWindowCache`),
score-based methods a pool of the kept entries per KV head (:class:`~.compact_scored.CompactEvictionCache`), so
evicted entries free their memory. A new storage is registered as an :class:`EvictionStorage`::

    EVICTION_STORAGES.register("paged", EvictionStorage("...", make_paged_cache, positional_only=True))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...registry import Registry

if TYPE_CHECKING:
    from ...runtime import KVCache
    from .technique import EvictionCache, KVEvictTechnique

__all__ = ["EVICTION_STORAGES", "EvictionStorage"]


@dataclass(frozen=True)
class EvictionStorage:
    """One way of storing the kept entries.

    Attributes:
        description: What the storage keeps.
        factory: The cache of one generation: ``factory(inner, owner)``.
        positional_only: Whether only :attr:`positional <.policies.EvictionMethod.positional>` methods can use it.
    """

    description: str
    factory: Callable[[KVCache, KVEvictTechnique], EvictionCache]
    positional_only: bool = False


def _compact(inner: KVCache, owner: KVEvictTechnique) -> EvictionCache:
    from .compact import CompactWindowCache
    from .compact_scored import CompactEvictionCache

    return CompactWindowCache(inner, owner) if owner.method.positional else CompactEvictionCache(inner, owner)


EVICTION_STORAGES: Registry[EvictionStorage] = Registry("KV eviction storage", "economize.kv_eviction_storages")
EVICTION_STORAGES.register(
    "compact",
    EvictionStorage(
        "only the kept entries: the sinks and a ring of recent entries (positional methods) or a pool of the kept "
        "entries per KV head (score-based methods)",
        _compact,
    ),
)

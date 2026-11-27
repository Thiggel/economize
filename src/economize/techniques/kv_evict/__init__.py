"""KV-cache eviction: StreamingLLM, H2O (during decoding or once at prefill), SnapKV and PyramidKV.

    import economize
    from economize.techniques.kv_evict import KVEvictConfig

    model = economize.apply(hf_model, KVEvictConfig(method="h2o", recent=128, heavy=128))
    result = model.decode(prompt, 64)
    model.techniques["kv_evict"].cost_summary(result)  # layer applications plus KV bytes held and read

The technique wraps every generation's cache, evicts only committed entries at the boundaries of exact passes, and
stores only the kept entries, so eviction frees memory and attention reads only what is kept, drafts included:
positional methods keep the sinks and a ring of recent entries (:class:`CompactWindowCache`), score-based methods a
pool of the kept entries per KV head (:class:`CompactEvictionCache`). New eviction rules are registered in
:data:`EVICTION_METHODS` (see :mod:`.policies`). Lossy and training-free.
"""

from __future__ import annotations

from .compact import CompactWindowCache
from .compact_scored import CompactEvictionCache
from .policies import (
    EVICTION_METHODS,
    EvictionMethod,
    H2OEviction,
    H2OPrefillEviction,
    PassInfo,
    PyramidKVEviction,
    SnapKVEviction,
    StreamingEviction,
    candidates,
    keep_top,
)
from .storage import EVICTION_STORAGES, EvictionStorage
from .tap import AttentionSink, AttentionTap, attention_probs, iter_attention_probs
from .technique import POOLINGS, EvictionCache, KVEvictConfig, KVEvictTechnique, PendingScores, WindowEvictionCache

__all__ = [
    "EVICTION_METHODS",
    "EVICTION_STORAGES",
    "POOLINGS",
    "AttentionSink",
    "AttentionTap",
    "CompactEvictionCache",
    "CompactWindowCache",
    "EvictionCache",
    "EvictionMethod",
    "EvictionStorage",
    "H2OEviction",
    "H2OPrefillEviction",
    "KVEvictConfig",
    "KVEvictTechnique",
    "PassInfo",
    "PendingScores",
    "PyramidKVEviction",
    "SnapKVEviction",
    "StreamingEviction",
    "WindowEvictionCache",
    "attention_probs",
    "candidates",
    "iter_attention_probs",
    "keep_top",
]

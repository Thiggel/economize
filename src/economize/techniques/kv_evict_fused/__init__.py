"""SnapKV / prompt-time H2O / PyramidKV decoded on a fused attention kernel over compact pools (``kv_evict_fused``).

For methods that select once after the prompt (``"snapkv"``, ``"pyramidkv"``, ``"h2o_prefill"``) the kept prompt
entries never change afterwards. ``kv_evict_fused`` stores every covered layer like ``kv_evict`` does
(:class:`~economize.techniques.kv_evict.CompactEvictionCache`): after the prompt pass the pool of every row and KV head
holds only the kept prompt entries, the generated entries are appended behind them, and the evicted entries free their
memory. A registered fused attention kernel (``"economize"``) then decodes over ``kept + generated`` keys per head
under the per-head mask the cache builds::

    import economize
    import economize.attention
    from economize.techniques.kv_evict_fused import FusedKVEvictConfig

    economize.attention.install()
    hf_model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="economize")
    model = economize.apply(hf_model, FusedKVEvictConfig(method="snapkv", heavy=1024, observation_window=32))

The selection, the keep masks and the byte accounting are those of ``kv_evict`` with the same settings, so greedy
outputs equal those of ``kv_evict`` up to the summation order of the softmax. The pools are reallocated as they
grow, so the technique decodes eagerly (no CUDA graphs).
"""

from __future__ import annotations

from .fused import FusedEvictionCache, FusedKVEvictConfig, FusedKVEvictTechnique

__all__ = ["FusedEvictionCache", "FusedKVEvictConfig", "FusedKVEvictTechnique"]

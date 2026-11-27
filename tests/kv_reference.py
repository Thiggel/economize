"""Numerical references of the KV-cache techniques, for tests only.

The library stores every KV technique for real (packed KIVI codes, compacted eviction). The references here keep the
dense buffers and rewrite or mask them in place, which is easy to check by eye; tests compare the real storages to
them up to floating-point noise. Eviction references hide the evicted entries from attention by masking the dense
cache, which holds every entry.
"""

from __future__ import annotations

from typing import Any

import torch

from economize.runtime import KVCache
from economize.techniques._kv import CacheWrapper, innermost, layer_indices
from economize.techniques.kv_evict import EvictionCache, KVEvictTechnique, WindowEvictionCache
from economize.techniques.kv_evict.technique import _capturing
from economize.techniques.kv_quant.kivi import KIVICache, KIVITechnique, quantize, value_group


def _hide(mask: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return mask & ~hidden
    return mask.masked_fill(hidden, torch.finfo(mask.dtype).min)


class ReferenceKIVICache(KIVICache):
    """KIVI quantized in place: every block KIVI quantizes is replaced by its dequantized values in the dense
    buffers of the inner cache (quantize, then dequantize in the cache dtype)."""

    def _apply_jobs(self, jobs: dict[tuple[str, int, int], list[int]]) -> None:
        base = innermost(self.inner)
        layers = [i for i in self.positional_buffers() if self.covers(i)]
        for (kind, start, stop), rows in jobs.items():
            for layer_idx in layers:
                keys, values = base.read(layer_idx)
                buffer = keys if kind == "k" else values
                index = torch.tensor(rows, device=buffer.device)
                block = buffer[index, :, start:stop]
                buffer[index, :, start:stop] = self._quantize(block, kind)

    def _quantize(self, block: torch.Tensor, kind: str) -> torch.Tensor:
        rows, heads, tokens, dim = block.shape
        g = self.config.group_size
        if kind == "k":  # per channel, groups of g tokens
            grouped, axis = block.reshape(rows, heads, tokens // g, g, dim), 3
        else:  # per token, groups of g channels
            group = value_group(dim, g)
            grouped, axis = block.reshape(rows, heads, tokens, dim // group, group), 4
        codes, scale, low = quantize(grouped, self.config.bits, dim=axis)
        return (codes * scale + low).to(block.dtype).reshape(block.shape)


def use_reference_kivi(model: Any, name: str = "kivi") -> None:
    """Make the KIVI technique ``name`` of an applied ``model`` wrap its caches with :class:`ReferenceKIVICache`."""
    technique = model.techniques[name]
    assert isinstance(technique, KIVITechnique)
    layers = layer_indices(technique.config.layers, technique.adapter)

    def make_wrapper(cache: Any) -> CacheWrapper:
        return ReferenceKIVICache(cache, technique.config, layers)

    technique.make_wrapper = make_wrapper  # type: ignore[method-assign]


class ReferenceEvictionCache(EvictionCache):
    """Score-based eviction over the dense cache: every entry stays stored, and attention masks hide the entries the
    keep masks evicted. Padding queries keep their mask."""

    def attention_mask(self, layer_idx: int, mask: torch.Tensor | None) -> torch.Tensor | None:
        if mask is None or layer_idx not in self.keep:
            return mask
        if not self.evicted and not _capturing(mask):
            return mask
        keep = self.keep.view(layer_idx, self.active_rows).to(mask.device)
        keep = keep.repeat_interleave(self.owner.query_group(layer_idx), dim=1)[:, :, None, : mask.shape[-1]]
        slots = self.active_slots.to(mask.device)
        padding = (slots == self.trash_slot).view(-1, 1, slots.shape[-1], 1)
        return _hide(mask, ~keep & ~padding)


class ReferenceWindowCache(WindowEvictionCache):
    """Positional eviction over the dense cache: attention masks hide the slots ``sinks <= slot < cut`` of every
    row (in the query heads :meth:`evicting_heads` selects)."""

    def attention_mask(self, layer_idx: int, mask: torch.Tensor | None) -> torch.Tensor | None:
        if mask is None or not self.covers(layer_idx):
            return mask
        if not _capturing(mask) and all(cut <= self.method.sinks for cut in self._cuts):
            return mask
        cut = self._sync(mask.device)
        assert cut is not None
        rows = self.active_rows
        if rows is not None:
            cut = cut.index_select(0, rows.to(cut.device))
        slot = torch.arange(mask.shape[-1], device=mask.device)
        hidden = (slot >= self.method.sinks) & (slot < cut[:, None])
        slots = self.active_slots.to(mask.device)
        padding = (slots == self.trash_slot).view(-1, 1, slots.shape[-1], 1)
        hidden = hidden[:, None, None, :] & ~padding
        heads = self.evicting_heads(layer_idx, mask.device)
        if heads is not None:
            hidden = hidden & heads
        return _hide(mask, hidden)

    def evicting_heads(self, layer_idx: int, device: torch.device) -> torch.Tensor | None:
        """``[1, H_q, 1, 1]`` booleans of the query heads that evict, ``None`` for all of them."""
        return None


class ReferenceDuoCache(ReferenceWindowCache):
    """DuoAttention over the dense cache: every KV head keeps every entry, and the masks hide the evicted range in
    the query heads of the streaming KV heads (the storage DuoAttention had before it stored its heads apart)."""

    def __init__(self, inner: KVCache, owner: Any) -> None:
        self.streaming = owner.streaming
        self._groups = {layer: owner.query_group(layer) for layer in self.streaming}
        self._heads: dict[int, torch.Tensor] = {}
        super().__init__(inner, owner)

    def covers(self, layer_idx: int) -> bool:
        return layer_idx in self.streaming and super().covers(layer_idx)

    def evicting_heads(self, layer_idx: int, device: torch.device) -> torch.Tensor | None:
        heads = self._heads.get(layer_idx)
        if heads is None or heads.device != device:
            query = [h for h in self.streaming[layer_idx] for _ in range(self._groups[layer_idx])]
            heads = self._heads[layer_idx] = torch.tensor(query, device=device).view(1, -1, 1, 1)
        return heads


def use_reference_eviction(model: Any, name: str = "kv_evict") -> None:
    """Make the eviction technique ``name`` of an applied ``model`` keep every entry in the dense cache and mask the
    evicted ones (:class:`ReferenceWindowCache`, :class:`ReferenceDuoCache` for ``duo_attention``, or
    :class:`ReferenceEvictionCache`)."""
    technique = model.techniques[name]
    assert isinstance(technique, KVEvictTechnique)

    def make_wrapper(cache: KVCache) -> CacheWrapper:
        if hasattr(technique, "streaming"):
            return ReferenceDuoCache(cache, technique)
        if technique.method.positional:
            return ReferenceWindowCache(cache, technique)
        return ReferenceEvictionCache(cache, technique)

    technique.make_wrapper = make_wrapper  # type: ignore[method-assign]

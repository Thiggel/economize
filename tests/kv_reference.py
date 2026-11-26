"""Numerical references of the KV-cache techniques, for tests only.

The library stores every KV technique for real (packed KIVI codes, compacted eviction). The references here keep the
dense buffers and rewrite or mask them in place, which is easy to check by eye; tests compare the real storages to
them up to floating-point noise.
"""

from __future__ import annotations

from typing import Any

import torch

from economize.techniques._kv import CacheWrapper, innermost, layer_indices
from economize.techniques.kv_quant.kivi import KIVICache, KIVITechnique, quantize, value_group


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

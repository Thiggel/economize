"""Entry codecs: the storage format of single K/V entries, provided by a KV-quantization wrapper.

A wrapper that stores some layers in buffers it owns (the compact caches of ``kv_evict``, ``kv_evict_fused`` and
``duo_attention``) never passes those layers' writes to the cache it wraps. When that cache is a quantizing wrapper,
the quantization still applies to them through the inner wrapper's :class:`EntryCodec`
(:meth:`~.wrapper.CacheWrapper.entry_codec`): the owning wrapper stores ``encode(states)`` in its buffers, moves and
evicts those codes entry by entry, and hands ``decode(codes)`` to attention. A codec therefore has to encode every
entry (one token of one KV head) on its own, independently of the entries around it.

:class:`IdentityCodec` stores the states as they are; :func:`codec_of` returns the codec of the cache an owning
wrapper wraps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from ...runtime import KVCache

__all__ = ["EntryCodec", "IdentityCodec", "Kind", "codec_of"]

#: Which half of an entry a codec call handles: ``0`` keys, ``1`` values.
Kind = Literal[0, 1]


class EntryCodec(ABC):
    """The storage format of single K/V entries of each cache layer.

    ``encode`` maps states ``[B, H, S, D]`` to codes ``[B, H, S, W]`` whose last dimension holds everything the
    entry needs (its quantized values and its scale), so codes can be indexed, gathered and copied along the first
    three dimensions like the states. ``decode`` inverts it into the dtype the layer wrote.
    """

    @abstractmethod
    def encode(self, states: torch.Tensor, layer_idx: int, kind: Kind) -> torch.Tensor:
        """The codes ``[B, H, S, W]`` of the keys (``kind`` 0) or values (``kind`` 1) ``states`` of a layer."""

    @abstractmethod
    def decode(self, codes: torch.Tensor, layer_idx: int, kind: Kind) -> torch.Tensor:
        """The states that ``codes`` (from :meth:`encode`) stand for, in the dtype the layer wrote."""

    @abstractmethod
    def entry_bytes(self, layer_idx: int, dim: int, dtype: torch.dtype) -> float:
        """Stored bytes of one key (or value) of head size ``dim`` written in ``dtype`` by layer ``layer_idx``."""


class IdentityCodec(EntryCodec):
    """Entries stored as written (the codec of a cache that does not quantize)."""

    def encode(self, states: torch.Tensor, layer_idx: int, kind: Kind) -> torch.Tensor:
        return states

    def decode(self, codes: torch.Tensor, layer_idx: int, kind: Kind) -> torch.Tensor:
        return codes

    def entry_bytes(self, layer_idx: int, dim: int, dtype: torch.dtype) -> float:
        return float(dim * torch.empty((), dtype=dtype).element_size())


def codec_of(cache: KVCache) -> EntryCodec:
    """The :class:`EntryCodec` of the entries a wrapper over ``cache`` stores itself: the codec ``cache`` provides
    (:meth:`~.wrapper.CacheWrapper.entry_codec`), or the :class:`IdentityCodec` of a cache that provides none."""
    provide = getattr(cache, "entry_codec", None)
    codec = provide() if callable(provide) else None
    return codec if isinstance(codec, EntryCodec) else IdentityCodec()

"""The ``duo_attention`` technique: full attention for retrieval heads, a StreamingLLM window for streaming heads.

DuoAttention (Xiao et al., ICLR 2025) splits the KV heads of every layer into retrieval heads, which keep the whole
cache, and streaming heads, which keep the first ``sinks`` entries and the ``recent`` most recent ones. The split
comes from gate values trained per KV head (read by :mod:`.pattern`, trained by :mod:`.objective`); the prompt is
attended in full by every head, and the streaming heads' caches are trimmed afterwards, so during decoding a
streaming head attends to the sinks, the last ``recent`` committed entries and the entries of the running pass.

The technique is the positional ``"streaming"`` method of :mod:`economize.techniques.kv_evict` restricted to the
streaming heads. :class:`DuoAttentionCache` stores the two kinds of heads apart: the retrieval heads of a layer in
the inner cache (a buffer of ``H_retrieval`` heads over every slot), its streaming heads in the sinks and ring of
:class:`~economize.techniques.kv_evict.CompactWindowCache` (``sinks + recent + headroom + 1`` slots), so the evicted
entries of the streaming heads free their memory. A layer whose heads all stream is stored like ``kv_evict``. It
keeps one cut per row, reads nothing back from the device and runs under CUDA graphs. With
``attn_implementation="economize"`` the decode kernel skips every K/V tile that no query head of a KV head sees, so
a streaming head reads only the tiles of its sinks and its window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, TypedDict

import torch

from ...core.config import TechniqueConfig
from ...core.metadata import Exclusion, Family, Saving, TechniqueInfo
from ...core.technique import Technique, register_technique
from ...errors import ConfigError
from ...runtime import KVCache
from ...runtime.transfer import device_tensor
from ...validation import check_number
from .._kv import CacheWrapper, layer_indices
from ..kv_evict.compact import _FRESH, _NARROW, CompactWindowCache
from ..kv_evict.technique import KVEvictConfig, KVEvictTechnique, check_storable
from ..prune.technique import DepthPruneTechnique
from .pattern import full_attention_heads, read_pattern, read_scores

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ...arch import ArchAdapter

__all__ = ["DuoAttentionCache", "DuoAttentionConfig", "DuoAttentionFields", "DuoAttentionTechnique", "streaming_heads"]


class DuoAttentionFields(TypedDict, total=False):
    """The fields of :class:`DuoAttentionConfig` other than ``pattern``, as keyword arguments."""

    method: str
    sinks: int | None
    recent: int
    heavy: int
    observation_window: int
    kernel_size: int
    pooling: str
    beta: int
    layers: tuple[int, ...]
    headroom: int
    sparsity: float | None
    threshold: float | None


@dataclass(frozen=True)
class DuoAttentionConfig(KVEvictConfig):
    """DuoAttention: a trained split of the KV heads into retrieval and streaming heads.

    Attributes:
        pattern: The gate values per layer and KV head: a pattern directory of the reference
            (``full_attention_heads.tsv``), a path to such a file, or the values inline (one tuple per decoder
            layer, one value per KV head of the layer).
        sparsity: Share of streaming heads among the heads of the covered layers; the threshold is that quantile of
            their gate values. 0.5 as in the reference's examples; the paper keeps a quarter of the heads full for
            multi-head attention and half for grouped-query attention.
        threshold: Used when ``sparsity`` is ``None``: heads with a gate value at or above it keep full attention.
        sinks: First entries a streaming head always sees (64 as in the reference).
        recent: Most recent committed entries a streaming head sees (256 as in the reference).
        layers: 1-indexed layers whose streaming heads evict (empty: the ``"layers"`` that the pattern directory's
            ``config.json`` lists, else every layer); the heads of other layers keep full attention, and the sparsity
            counts only the covered layers' heads. A pattern trained by
            :func:`~economize.techniques.duo_attention.train_pattern` on a model with sliding-window layers lists
            its global layers there.

    ``headroom`` sizes the streaming heads' ring as in :class:`~economize.techniques.kv_evict.KVEvictConfig`; the
    remaining fields belong to the ``"streaming"`` method and keep their defaults (``storage`` must stay ``None``).
    :meth:`from_pattern` reads a pattern directory together with its sink and recent sizes.
    """

    technique: ClassVar[str] = "duo_attention"
    registered_storage: ClassVar[bool] = False  # stored by DuoAttentionCache
    pattern: str | tuple[tuple[float, ...], ...] = ()
    sparsity: float | None = 0.5
    threshold: float | None = None
    sinks: int | None = 64

    def __post_init__(self) -> None:
        if self.method != "streaming":
            raise ConfigError(f"duo_attention evicts like StreamingLLM (method 'streaming'), got {self.method!r}")
        if self.sinks is None:
            raise ConfigError("duo_attention needs a number of sinks")
        super().__post_init__()
        if isinstance(self.pattern, Path):
            object.__setattr__(self, "pattern", str(self.pattern))
        if not isinstance(self.pattern, str):  # from_dict hands inner lists back as lists
            try:
                rows = tuple(tuple(float(value) for value in row) for row in self.pattern)
            except (TypeError, ValueError):
                raise ConfigError("duo_attention pattern must be a path or rows of gate values") from None
            object.__setattr__(self, "pattern", rows)
        if not self.pattern:
            raise ConfigError("duo_attention needs a head pattern (a pattern directory, a .tsv file or gate values)")
        if (self.sparsity is None) == (self.threshold is None):
            raise ConfigError("duo_attention takes either a sparsity or a threshold (set the other to None)")
        if self.sparsity is not None:
            check_number("sparsity", self.sparsity, low=0, high=1, closed_high=True)
        if self.threshold is not None:
            check_number("threshold", self.threshold)

    @classmethod
    def from_pattern(cls, path: str | Path, **fields: Unpack[DuoAttentionFields]) -> DuoAttentionConfig:
        """The configuration of a reference pattern directory ``path``: its gate values, and its ``config.json``'s
        ``sink_size`` and ``recent_size`` unless ``fields`` sets ``sinks`` or ``recent``."""
        files = read_pattern(path)
        settings: DuoAttentionFields = {}
        if files.sinks is not None:
            settings["sinks"] = files.sinks
        if files.recent is not None:
            settings["recent"] = files.recent
        merged: DuoAttentionFields = {**settings, **fields}
        return cls(pattern=str(path), **merged)

    def covered_layers(self) -> tuple[int, ...]:
        """The 1-indexed layers whose streaming heads evict: :attr:`layers`, else the trained layers recorded in the
        pattern directory's ``config.json`` (empty: every layer)."""
        if self.layers or not isinstance(self.pattern, str) or not Path(self.pattern).is_dir():
            return self.layers
        return read_pattern(self.pattern).layers

    def scores(self) -> tuple[tuple[float, ...], ...]:
        """The gate values per decoder layer and KV head (read from the file of a path pattern), clipped to
        ``[0, 1]``."""
        if isinstance(self.pattern, str):
            return read_scores(self.pattern)
        return tuple(tuple(min(max(value, 0.0), 1.0) for value in row) for row in self.pattern)

    def validate(self, adapter: ArchAdapter) -> None:
        super().validate(adapter)
        streaming_heads(self, adapter)


def streaming_heads(config: DuoAttentionConfig, adapter: ArchAdapter) -> dict[int, tuple[bool, ...]]:
    """Per cache layer (0-indexed) with at least one streaming head, ``True`` for each streaming KV head.

    Rows of layers that attend over another layer's cache (KV sharing) are not read: a shared cache layer follows the
    row of the layer that writes it.

    Raises:
        ConfigError: The pattern does not have one row per decoder layer and one value per KV head.
    """
    scores = config.scores()
    if len(scores) != adapter.num_layers:
        raise ConfigError(f"duo_attention pattern has {len(scores)} layers, the model {adapter.num_layers}")
    covered = layer_indices(config.covered_layers(), adapter)
    rows: dict[int, tuple[float, ...]] = {}
    for index in range(1, adapter.num_layers + 1):
        if adapter.kv_source(index) != index or (covered is not None and index - 1 not in covered):
            continue
        kv_heads = adapter.head_geometry(index).kv_heads
        if len(scores[index - 1]) != kv_heads:
            raise ConfigError(
                f"duo_attention pattern has {len(scores[index - 1])} values for layer {index}, which has "
                f"{kv_heads} KV heads"
            )
        rows[index - 1] = scores[index - 1]
    full = full_attention_heads(list(rows.values()), config.sparsity, config.threshold)
    return {layer: tuple(not f for f in heads) for layer, heads in zip(rows, full, strict=True) if not all(heads)}


class DuoAttentionCache(CompactWindowCache):
    """The cache of one generation under DuoAttention: a :class:`~economize.techniques.kv_evict.CompactWindowCache`
    for the streaming heads, the inner cache for the retrieval heads.

    In a layer with both kinds of heads the retrieval heads' K/V go to the inner cache (which allocates a buffer of
    their heads only) and the streaming heads' K/V to the owned sinks and ring. Attention gets both laid out over the
    logical slots, ``[B', H_kv, slots, D]`` (a transient copy per pass and layer, assembled from the two stores),
    under the layer's mask with the evicted range hidden in the streaming query heads, so every head sees what it
    would see in a dense cache with the streaming heads' evicted entries masked. A layer whose heads all stream is
    stored and attended like ``kv_evict``.

    Attributes:
        streaming: Per covered cache layer, ``True`` for each streaming KV head (layers without one are not covered).
    """

    def __init__(self, inner: KVCache, owner: DuoAttentionTechnique) -> None:
        self.streaming = owner.streaming
        self._groups = {layer: owner.query_group(layer) for layer in self.streaming}
        self._heads: dict[int, torch.Tensor] = {}  # per mixed cache layer: [1, H_q, 1, 1] on the cache's device
        self._split: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # per mixed layer: retrieval, streaming heads
        super().__init__(inner, owner)

    def covers(self, layer_idx: int) -> bool:
        return layer_idx in self.streaming and super().covers(layer_idx)

    def _mixed(self, layer_idx: int) -> bool:
        """Whether covered cache layer ``layer_idx`` has retrieval heads too."""
        return not all(self.streaming[layer_idx])

    def owned_buffers(self) -> dict[int, torch.Tensor]:
        stand_ins = {}
        for layer, keys in self._store.keys.items():
            dim, dtype = self._stand_in_geometry(layer, keys)
            heads = len(self.streaming[layer])
            stand_ins[layer] = self.stand_in(keys.shape[0], heads, self.num_slots, dim, dtype, keys.device)
        return stand_ins

    def _place_heads(self, device: torch.device) -> None:
        """Copy the head split of every mixed layer to ``device`` (kept at fixed addresses for CUDA graphs)."""
        for layer, heads in self.streaming.items():
            if not self._mixed(layer):
                continue
            current = self._heads.get(layer)
            if current is None or current.device != device:
                query = [h for h in heads for _ in range(self._groups[layer])]
                self._heads[layer] = device_tensor(query, device, torch.bool).view(1, -1, 1, 1)
                retrieval = [index for index, h in enumerate(heads) if not h]
                streaming = [index for index, h in enumerate(heads) if h]
                self._split[layer] = (device_tensor(retrieval, device), device_tensor(streaming, device))

    def _heads_on(self, layer_idx: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The streaming query heads ``[1, H_q, 1, 1]`` and the retrieval and streaming KV head indices of mixed
        layer ``layer_idx`` on ``device``."""
        heads = self._heads.get(layer_idx)
        if heads is None or heads.device != device:
            self._place_heads(device)
            heads = self._heads[layer_idx]
        return (heads, *self._split[layer_idx])

    def _sync(self, device: torch.device | None = None) -> torch.Tensor | None:
        target = super()._sync(device)
        if target is not None:
            self._place_heads(target.device)  # outside any recorded graph: the pass boundary
        return target

    # ---- masks --------------------------------------------------------------------------------------------------
    def attention_mask(self, layer_idx: int, mask: torch.Tensor | None) -> torch.Tensor | None:
        if not self._owns(layer_idx) or not self._mixed(layer_idx):
            return super().attention_mask(layer_idx, mask)
        kind, labels = self._plan(layer_idx, mask)
        if not isinstance(mask, torch.Tensor):  # only a prompt pass gets here: the new keys alone, in order
            return mask
        heads = self._heads_on(layer_idx, mask.device)[0]
        if kind == _FRESH:
            span = self._span(self._query_slots())
            if span is not None:
                return mask[..., span[0] : span[1]]
            return self._visible(mask, labels, heads)
        return self._hidden_in_streaming(mask, labels, heads)

    def _hidden_in_streaming(self, mask: torch.Tensor, labels: torch.Tensor, heads: torch.Tensor) -> torch.Tensor:
        """``mask`` over the logical slots without, in the streaming query heads ``heads``, the slots the streaming
        heads do not hold (``labels`` ``[B', K]``: the logical slots they hold after the write) and the evicted range.
        Padding queries keep their mask."""
        labels = labels.to(mask.device)
        batch = labels.shape[0]
        present = torch.zeros(batch, self.num_slots + 1, dtype=torch.bool, device=mask.device)
        present.scatter_(1, torch.where(labels >= 0, labels, torch.full_like(labels, self.num_slots)), True)
        slot = torch.arange(self.num_slots, device=mask.device)
        cut = self._cut(mask.device)
        hidden = ~present[:, : self.num_slots] | ((slot >= self.sinks) & (slot < cut[:, None]))
        hidden = hidden[:, : mask.shape[-1]]
        padding = (self._query_slots(batch).to(mask.device) == self.trash_slot)[:, None, :, None]
        hidden = hidden[:, None, None, :] & ~padding & heads
        if mask.dtype == torch.bool:
            return mask & ~hidden
        return mask.masked_fill(hidden, torch.finfo(mask.dtype).min)

    # ---- writes -------------------------------------------------------------------------------------------------
    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._owns(layer_idx) or not self._mixed(layer_idx):
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        route = self._route.pop(layer_idx, None)
        if route is None:
            raise ConfigError(
                f"cache layer {layer_idx} was written without the duo_attention layer hook (its cache needs it)"
            )
        kind, labels = route
        _, retrieval, streaming = self._heads_on(layer_idx, key_states.device)
        retrieval_k, retrieval_v = key_states.index_select(1, retrieval), value_states.index_select(1, retrieval)
        if kind == _FRESH:
            # The inner cache stores the retrieval heads in its own format; the codec encodes every entry on its
            # own, so decoding the codes of all heads gives what each store hands back.
            key_codes, value_codes = self._encode(layer_idx, key_states, value_states)
            self.inner.write(layer_idx, retrieval_k, retrieval_v)
            self._prune_write(layer_idx, key_codes.index_select(1, streaming), value_codes.index_select(1, streaming))
            return self._decode(layer_idx, key_codes, value_codes)
        stream_k, stream_v = self._encode(
            layer_idx, key_states.index_select(1, streaming), value_states.index_select(1, streaming)
        )
        full_k, full_v = self.inner.update(retrieval_k, retrieval_v, layer_idx, *args, **kwargs)
        if kind == _NARROW:
            ring_k, ring_v = self._ring_write(layer_idx, stream_k, stream_v, labels)
        else:
            ring_k, ring_v = self._owned(layer_idx)
            ring_k = torch.cat([ring_k, stream_k.to(ring_k.dtype)], dim=2)
            ring_v = torch.cat([ring_v, stream_v.to(ring_v.dtype)], dim=2)
            self._prune_write(layer_idx, stream_k, stream_v)
        ring_k, ring_v = self._decode(layer_idx, ring_k, ring_v)
        return (
            self._assemble(full_k, ring_k, labels, retrieval, streaming),
            self._assemble(full_v, ring_v, labels, retrieval, streaming),
        )

    def _assemble(
        self, full: torch.Tensor, ring: torch.Tensor, labels: torch.Tensor, retrieval: torch.Tensor,
        streaming: torch.Tensor,
    ) -> torch.Tensor:
        """The retrieval heads' buffer ``full`` ``[B', H_r, slots, D]`` and the streaming heads' keys ``ring``
        ``[B', H_s, K, D]`` at logical slots ``labels`` ``[B', K]`` as one ``[B', H_kv, slots, D]`` tensor."""
        batch, _, slots, dim = full.shape
        out = full.new_empty(batch, retrieval.shape[0] + streaming.shape[0], slots, dim)
        out.index_copy_(1, retrieval, full)
        out.index_copy_(1, streaming, self._spread(ring.to(full.dtype), labels))
        return out

    def write(self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if not self._owns(layer_idx) or not self._mixed(layer_idx):
            super().write(layer_idx, key_states, value_states)
            return
        _, retrieval, streaming = self._heads_on(layer_idx, key_states.device)
        self.inner.write(layer_idx, key_states.index_select(1, retrieval), value_states.index_select(1, retrieval))
        self._store_write(
            layer_idx,
            *self._encode(layer_idx, key_states.index_select(1, streaming), value_states.index_select(1, streaming)),
        )

    def read(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._owns(layer_idx) or not self._mixed(layer_idx):
            return super().read(layer_idx)
        if layer_idx not in self._store.keys:
            raise KeyError(f"layer {layer_idx} has not written to the cache yet")
        full_k, full_v = self.inner.read(layer_idx)
        _, retrieval, streaming = self._heads_on(layer_idx, full_k.device)
        ring_k, ring_v = self._decode(layer_idx, *self._owned(layer_idx))
        held = self._owned_held(layer_idx)
        return (
            self._assemble(full_k, ring_k, held, retrieval, streaming),
            self._assemble(full_v, ring_v, held, retrieval, streaming),
        )

    # ---- accounting ---------------------------------------------------------------------------------------------
    def _window_bytes(
        self, layer_idx: int, keys: torch.Tensor, committed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        whole = self.dense_bytes(keys, committed)
        streaming = sum(self.streaming[layer_idx])
        entries = committed * keys.shape[1] - self._hidden_counts(committed) * streaming
        return entries * 2.0 * self._entry_bytes(layer_idx, keys), whole

    def kept(self, layer_idx: int) -> torch.Tensor | None:
        kept = super().kept(layer_idx)
        if kept is None:
            return None
        full = ~torch.tensor(self.streaming[layer_idx])
        return kept | full[None, :, None]


@register_technique
class DuoAttentionTechnique(KVEvictTechnique):
    """DuoAttention: retrieval heads keep the full KV cache, streaming heads keep attention sinks and a recent window.

    See :class:`DuoAttentionConfig`. Training-free given a trained pattern; no parameters. The objective
    ``"duo_attention_gates"`` (:func:`~economize.techniques.duo_attention.train_pattern`) trains a pattern for any
    model.

    Attributes:
        streaming: Per cache layer with at least one streaming head, ``True`` for each streaming KV head.
    """

    name: ClassVar[str] = DuoAttentionConfig.technique
    config_class: ClassVar[type[DuoAttentionConfig]] = DuoAttentionConfig
    info = TechniqueInfo(
        family=Family.KV_EVICTION,
        saves=Saving.KV_MEMORY | Saving.COMPUTE,
        lossless=False,
        excludes=(
            Exclusion(
                Family.SPARSE_DECODE, "the sparse reads index the logical slots, which the streaming heads compact"
            ),
        ),
    )
    config: DuoAttentionConfig

    def __init__(self, config: DuoAttentionConfig, adapter: ArchAdapter) -> None:
        super().__init__(config, adapter)
        self.streaming = streaming_heads(config, adapter)

    @classmethod
    def conflict(
        cls, config: TechniqueConfig | None, other: type[Technique], other_config: TechniqueConfig | None
    ) -> str | None:
        """Also refuses depth pruning, which removes layers before the pattern is read: the pattern's rows address
        the layers of the model it was trained on."""
        reason = super().conflict(config, other, other_config)
        if reason is None and issubclass(other, DepthPruneTechnique):
            reason = (
                f"{cls.name} cannot be combined with {other.name}: its head pattern has one row per layer of the "
                f"unpruned model; save the pruned model and apply {cls.name} to it with the removed layers' rows "
                "dropped from the pattern"
            )
        return reason

    def make_wrapper(self, cache: KVCache) -> CacheWrapper:
        check_storable(self.name, cache)
        return DuoAttentionCache(cache, self)

    def describe(self) -> dict[str, object]:
        """The window of the streaming heads and how many KV heads stream."""
        heads = sum(
            self.adapter.head_geometry(i).kv_heads
            for i in range(1, self.adapter.num_layers + 1)
            if self.adapter.kv_source(i) == i
        )
        streaming = sum(sum(row) for row in self.streaming.values())
        return {
            **super().describe(),
            "streaming_heads": streaming,
            "kv_heads": heads,
            "sparsity": streaming / heads if heads else 0.0,
        }

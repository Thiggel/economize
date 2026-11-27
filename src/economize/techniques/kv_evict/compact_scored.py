"""Physical storage for score-based eviction (H2O, SnapKV, PyramidKV): a pool of the kept entries per KV head.

Score-based methods keep different entries in every KV head, so a covered layer's K/V live in a pool
``[B, H_kv, C, D]`` that :class:`CompactEvictionCache` owns (the inner cache never allocates the layer), in
the format of the eviction cache's :attr:`~.technique.EvictionCache.codec` (fp8 bytes and scales over a ``kv_fp8``
cache). A label tensor ``[B, H_kv, C]`` records the logical slot (the position) of every pool column, ``-1`` for a
hole. A pass appends its new K/V as ``Q`` columns behind the ``fill`` columns in use, and attention reads the first
``fill + Q`` columns, with the layer's mask gathered from the logical mask at the labels (per KV head, expanded to
the query heads): a query sees exactly the entries the dense cache would show it, the ones its mask allows and the
keep masks have not evicted.

Evicted entries leave the pool at the next pass boundary: after the method's ``before_pass`` and ``after_pass`` the
labels of evicted slots become holes, and so do the labels at or above an exact pass's frontier (uncommitted
drafts the pass rewrites). When the next pass does not fit, the pool is compacted (kept columns first, in a stable
order) into ``max kept + Q + headroom`` columns; when a boundary leaves at most half of the pool in use (SnapKV after
the prompt), it is reallocated to ``max kept + headroom`` columns, so the evicted entries free their memory.
Both read the number of kept entries back from the device. The keep masks and scores stay dense per slot
(``[B, H_kv, slots]`` booleans and fp32 scores, five bytes per slot and KV head), the methods' state.

Attention probabilities (from eager weights or the :class:`~.tap.AttentionTap`) arrive over the pool columns and are
scattered back to the logical slots (:meth:`~.technique.EvictionCache._to_slots`) before they add to the scores.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...errors import ConfigError
from ...runtime import KVCache
from ...runtime.transfer import device_tensor
from .technique import EvictionCache, _capturing

if TYPE_CHECKING:
    from .technique import KVEvictTechnique

__all__ = ["CompactEvictionCache"]

#: Pool columns are allocated in multiples of this.
_ALIGN = 64


def _round_up(n: int) -> int:
    return -(-max(n, 1) // _ALIGN) * _ALIGN


class CompactEvictionCache(EvictionCache):
    """An :class:`~.technique.EvictionCache` that stores only the kept entries of every covered layer (see the
    module docstring). Decodes eagerly (no CUDA graphs).

    Attributes:
        headroom: Spare pool columns behind the kept entries, for the passes until the next compaction.
        pool_keys: Per covered layer, the key pool ``[B, H_kv, C, D]``.
        pool_values: Per covered layer, the value pool ``[B, H_kv, C, D]``.
        labels: Per covered layer, the logical slot ``[B, H_kv, C]`` (int64) of every pool column, ``-1`` for none.
        fill: Per covered layer, the pool columns in use (the rest hold nothing).

    Raises:
        ConfigError: A covered layer gets no dense mask after its first write, a CUDA graph records a pass, or a
            layer is written without the eviction layer hook.
    """

    def __init__(self, inner: KVCache, owner: KVEvictTechnique) -> None:
        super().__init__(inner, owner)
        self.headroom = owner.config.headroom
        self.pool_keys: dict[int, torch.Tensor] = {}
        self.pool_values: dict[int, torch.Tensor] = {}
        self.labels: dict[int, torch.Tensor] = {}
        self.fill: dict[int, int] = {}
        self._route: dict[int, torch.Tensor] = {}  # per layer: the new columns' labels [B', H_kv, Q] of the next write
        self._read: dict[int, torch.Tensor] = {}  # per layer: the labels [B', H_kv, K] of the keys attention read last

    # ---- layout -------------------------------------------------------------------------------------------------
    def _owns(self, layer_idx: int) -> bool:
        return self.covers(layer_idx)

    def owned_buffers(self) -> dict[int, torch.Tensor]:
        stand_ins = {}
        for layer, keys in self.pool_keys.items():
            dim, dtype = self._stand_in_geometry(layer, keys)
            stand_ins[layer] = self.stand_in(keys.shape[0], keys.shape[1], self.num_slots, dim, dtype, keys.device)
        return stand_ins

    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.pool_keys or self.inner.has_layer(layer_idx)

    def _query_slots(self, batch: int | None = None) -> torch.Tensor:
        """``[B', Q]`` int64 logical slots of the pass's queries in the active rows."""
        slots = self.active_slots.long()
        if slots.dim() == 1:
            slots = slots[None].expand(self.active_batch_size if batch is None else batch, -1)
        return slots

    def _row_index(self, device: torch.device) -> torch.Tensor | None:
        rows = self.active_rows
        return None if rows is None else rows.to(device)

    def _to_slots(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` ``[B', H_kv, K]`` or ``[B', H_kv, Q, K]`` over the pool columns attention read, summed into the
        logical slots (``num_slots`` columns)."""
        if self.layer is None or self.layer not in self._read:
            return x
        labels = self._read[self.layer].to(x.device)
        slots = self.num_slots
        index = torch.where(labels >= 0, labels, torch.full_like(labels, slots))[..., : x.shape[-1]]
        index = index[:, :, None, :].expand_as(x) if x.dim() == 4 else index.expand_as(x)
        out = x.new_zeros(*x.shape[:-1], slots + 1)
        out.scatter_add_(-1, index, x)
        return out[..., :slots]

    # ---- masks --------------------------------------------------------------------------------------------------
    def attention_mask(self, layer_idx: int, mask: torch.Tensor | None) -> torch.Tensor | None:
        """The mask of the keys :meth:`update` returns for cache layer ``layer_idx``. Plans the layer's write (the
        labels of its new columns), so it runs once per layer and pass, from the eviction layer hook."""
        if not self._owns(layer_idx):
            return mask
        if isinstance(mask, torch.Tensor) and _capturing(mask):
            raise ConfigError("score-based KV eviction decodes eagerly: a CUDA graph cannot record its passes")
        slots = self._query_slots()
        if layer_idx not in self.pool_keys:  # the prompt pass: attention over the new K/V alone
            labels = self._plan(layer_idx, slots, None)
            if not isinstance(mask, torch.Tensor):
                return mask
            span = self._span(slots)
            if span is not None:
                return mask[..., span[0] : span[1]]
            return self._visible(mask, labels[:, :1], slots)
        if not isinstance(mask, torch.Tensor):
            raise ConfigError("compact KV eviction needs dense attention masks after the prompt pass")
        labels = self._plan(layer_idx, slots, mask.device)
        return self._visible(mask, labels, slots)

    @staticmethod
    def _span(slots: torch.Tensor) -> tuple[int, int] | None:
        """``(start, end)`` when every active row writes the same consecutive real slots, so the new keys are the
        mask's columns ``start:end`` (one device read per layer of a prompt pass)."""
        start = int(slots[0, 0])
        expected = torch.arange(start, start + slots.shape[1], device=slots.device)
        if start < 0 or not bool((slots == expected).all()):
            return None
        return start, start + slots.shape[1]

    def _visible(self, mask: torch.Tensor, labels: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """``mask`` ``[B' or 1, 1 or H_q, Q, S]`` at the keys with logical slots ``labels`` ``[B', H, K]`` (``H``
        is 1 or ``H_kv``; ``-1``: a hole). Padding queries see key 0 (an empty row would produce NaN); their outputs
        only feed K/V that no query reads."""
        labels = labels.to(mask.device)
        batch, heads, keys = labels.shape
        width = mask.shape[-1]
        if heads > 1:
            assert self.layer is not None
            labels = labels.repeat_interleave(self.owner.query_group(self.layer), dim=1)
            heads = labels.shape[1]
        heads = max(heads, mask.shape[1])
        queries = mask.shape[2]
        hidden = (labels < 0) | (labels >= width)
        index = torch.where(hidden, torch.zeros_like(labels), labels)
        index = index[:, :, None, :].expand(batch, heads, queries, keys)
        gathered = mask.expand(batch, heads, -1, -1).gather(-1, index)
        padding = (slots.to(mask.device) == self.trash_slot)[:, None, :, None]
        hidden_keys = hidden[:, :, None, :]
        if mask.dtype == torch.bool:
            gathered &= ~hidden_keys
            gathered[..., :1] |= padding
        else:
            gathered.masked_fill_(hidden_keys, torch.finfo(mask.dtype).min)
            gathered[..., :1].masked_fill_(padding, 0.0)
        return gathered

    # ---- writes -------------------------------------------------------------------------------------------------
    def _plan(self, layer_idx: int, slots: torch.Tensor, device: torch.device | None) -> torch.Tensor:
        """Prepare the pool of ``layer_idx`` for a write at ``slots`` ``[B', Q]`` and return the labels
        ``[B', H_kv, K]`` of the keys the write returns (a prompt pass: ``[B', 1, Q]``, the new keys alone)."""
        new = torch.where(slots != self.trash_slot, slots, torch.full_like(slots, -1))
        if layer_idx not in self.pool_keys:
            if self.active_rows is not None:
                raise RuntimeError("a cache layer must be first written for the whole batch, not inside selecting()")
            self._route[layer_idx] = new[:, None, :]
            self._read[layer_idx] = new[:, None, :]
            return new[:, None, :]
        labels = self.labels[layer_idx]
        new = new.to(labels.device)
        rows = self._row_index(labels.device)
        queries = new.shape[1]
        if self.fill[layer_idx] + queries > labels.shape[-1]:
            self._compact(layer_idx, queries + self.headroom)
            labels = self.labels[layer_idx]
        mine = labels if rows is None else labels.index_select(0, rows)
        # the pass rewrites its slots: an entry still labelled with one (a rejected draft) is gone
        written = torch.zeros(mine.shape[0], self.num_slots + 1, dtype=torch.bool, device=labels.device)
        written.scatter_(1, torch.where(new >= 0, new, torch.full_like(new, self.num_slots)), True)
        written[:, -1] = False
        index = torch.where(mine >= 0, mine, torch.full_like(mine, self.num_slots))
        stale = written[:, None, :].expand(-1, mine.shape[1], -1).gather(2, index)
        mine = mine.masked_fill(stale, -1)
        if rows is None:
            labels.copy_(mine)
        else:
            labels.index_copy_(0, rows, mine)
        heads = mine.shape[1]
        fresh = new[:, None, :].expand(-1, heads, -1)
        self._route[layer_idx] = fresh
        read = torch.cat([mine[:, :, : self.fill[layer_idx]], fresh], dim=2)
        self._read[layer_idx] = read
        return read

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._owns(layer_idx):
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if layer_idx not in self._route:
            raise ConfigError(
                f"cache layer {layer_idx} was written without the kv_evict layer hook (compact storage needs it)"
            )
        key_states, value_states = self.transform_update(key_states, value_states, layer_idx)
        return self._decode(layer_idx, *self._commit(layer_idx, *self._encode(layer_idx, key_states, value_states)))

    def write(self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if not self._owns(layer_idx):
            super().write(layer_idx, key_states, value_states)
            return
        key_states, value_states = self.transform_update(key_states, value_states, layer_idx)
        self._plan(layer_idx, self._query_slots(), key_states.device)
        self._commit(layer_idx, *self._encode(layer_idx, key_states, value_states))

    def _commit(
        self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write the planned pass's codes into the pool and return the codes of the keys and values attention
        reads."""
        fresh = self._route.pop(layer_idx)
        if layer_idx not in self.pool_keys:
            if key_states.shape[0] != self.inner.batch_size:
                wrote = key_states.shape[0]
                raise ConfigError(f"the cache holds {self.inner.batch_size} rows but a layer wrote {wrote}")
            batch, heads, queries, dim = key_states.shape
            capacity = _round_up(queries + self.headroom)
            keys = key_states.new_zeros(batch, heads, capacity, dim)
            values = value_states.new_zeros(batch, heads, capacity, dim)
            keys[:, :, :queries] = key_states
            values[:, :, :queries] = value_states.to(values.dtype)
            labels = torch.full((batch, heads, capacity), -1, dtype=torch.long, device=key_states.device)
            labels[:, :, :queries] = fresh.to(labels.device)
            self.pool_keys[layer_idx], self.pool_values[layer_idx] = keys, values
            self.labels[layer_idx], self.fill[layer_idx] = labels, queries
            self._read[layer_idx] = labels[:, :, :queries]
            return key_states, value_states
        keys, values, labels = self.pool_keys[layer_idx], self.pool_values[layer_idx], self.labels[layer_idx]
        start = self.fill[layer_idx]
        end = start + key_states.shape[2]
        rows = self._row_index(keys.device)
        if rows is None:
            keys[:, :, start:end] = key_states.to(keys.dtype)
            values[:, :, start:end] = value_states.to(values.dtype)
            labels[:, :, start:end] = fresh.to(labels.device)
        else:
            labels[:, :, start:end] = -1  # the other rows write nothing there
            keys[rows, :, start:end] = key_states.to(keys.dtype)
            values[rows, :, start:end] = value_states.to(values.dtype)
            labels[rows, :, start:end] = fresh.to(labels.device)
        self.fill[layer_idx] = end
        if rows is None:
            return keys[:, :, :end], values[:, :, :end]
        return keys.index_select(0, rows)[:, :, :end], values.index_select(0, rows)[:, :, :end]

    def read(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's K/V laid out over the logical slots (zeros where nothing is held), for readers that index
        the cache by position. Costs a dense ``[B', H_kv, slots, D]`` copy."""
        if not self._owns(layer_idx):
            return super().read(layer_idx)
        if layer_idx not in self.pool_keys:
            raise KeyError(f"layer {layer_idx} has not written to the cache yet")
        rows = self._row_index(self.labels[layer_idx].device)
        out = []
        for buffer_kind, buffer in enumerate((self.pool_keys[layer_idx], self.pool_values[layer_idx])):
            labels = self.labels[layer_idx]
            if rows is not None:
                buffer, labels = buffer.index_select(0, rows), labels.index_select(0, rows)
            buffer = self.codec.decode(buffer, layer_idx, 0 if buffer_kind == 0 else 1)
            index = torch.where(labels >= 0, labels, torch.full_like(labels, self.num_slots))
            dense = buffer.new_zeros(buffer.shape[0], buffer.shape[1], self.num_slots + 1, buffer.shape[3])
            dense.scatter_(2, index[..., None].expand_as(buffer), buffer)
            out.append(dense[:, :, : self.num_slots])
        return out[0], out[1]

    # ---- pool maintenance ---------------------------------------------------------------------------------------
    def _compact(self, layer_idx: int, spare: int, kept: int | None = None) -> None:
        """Move the kept columns of ``layer_idx`` to the front (in their order) of a new pool with ``spare``
        columns behind the most kept entries of any row and head. ``kept`` is that number if known."""
        labels = self.labels[layer_idx]
        valid = labels >= 0
        if kept is None:
            kept = int(valid.sum(-1).amax())
        capacity = _round_up(kept + spare)
        order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)[..., : min(kept, labels.shape[-1])]
        new_labels = labels.new_full((*labels.shape[:2], capacity), -1)
        new_labels[..., :kept] = labels.gather(-1, order)
        for pools in (self.pool_keys, self.pool_values):
            pool = pools[layer_idx]
            moved = pool.new_zeros(*pool.shape[:2], capacity, pool.shape[3])
            moved[:, :, :kept] = pool.gather(2, order[..., None].expand(-1, -1, -1, pool.shape[3]))
            pools[layer_idx] = moved
        self.labels[layer_idx], self.fill[layer_idx] = new_labels, kept

    def _drop(self) -> None:
        """Turn the columns of evicted entries into holes."""
        for layer_idx, labels in self.labels.items():
            if layer_idx not in self.keep:
                continue
            keep = self.keep[layer_idx].to(labels.device)
            index = torch.where(labels >= 0, labels, torch.zeros_like(labels))
            evicted = (labels >= 0) & ~keep.gather(2, index)
            labels.masked_fill_(evicted, -1)

    def _drop_uncommitted(self, frontier: list[int | None]) -> None:
        """Turn the columns at or above every known row's frontier into holes (the pass rewrites those slots)."""
        if not self.labels or all(f is None for f in frontier):
            return
        bound = [self.num_slots + 1 if f is None else f for f in frontier]
        for labels in self.labels.values():
            limit = device_tensor(bound, labels.device)[: labels.shape[0], None, None]
            labels.masked_fill_(labels >= limit, -1)

    def _shrink(self) -> None:
        """Reallocate the pools that use at most half of their columns (one device read for all layers)."""
        if not self.labels:
            return
        layers = list(self.labels)
        kept = torch.stack([(self.labels[i] >= 0).sum(-1).amax() for i in layers]).tolist()
        for layer_idx, count in zip(layers, kept, strict=True):
            if count + self.headroom <= self.labels[layer_idx].shape[-1] // 2:
                self._compact(layer_idx, self.headroom, int(count))

    # ---- pass boundaries ----------------------------------------------------------------------------------------
    def pass_begin(self, frontier: list[int | None]) -> None:
        super().pass_begin(frontier)
        self._drop_uncommitted(frontier)
        if self._info is not None:
            self._drop()

    def pass_end(self) -> None:
        evicting = self._info is not None
        super().pass_end()
        if evicting:
            self._drop()
            self._shrink()

    # ---- layout changes -----------------------------------------------------------------------------------------
    def on_gather(self, rows: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> None:
        for layer_idx, labels in self.labels.items():
            r = rows.to(labels.device)
            s, d = src.to(labels.device).long(), dst.to(labels.device).long()
            mine = labels.index_select(0, r)  # [R, H, C]
            moved = mine[..., None] == s[:, None, None, :]  # [R, H, C, J]
            overwritten = (mine[..., None] == d[:, None, None, :]).any(-1)
            target = d[:, None, None, :].expand_as(moved).gather(-1, moved.int().argmax(-1, keepdim=True))[..., 0]
            mine = torch.where(moved.any(-1), target, torch.where(overwritten, torch.full_like(mine, -1), mine))
            labels.index_copy_(0, r, mine)
            self.labels[layer_idx] = labels
        super().on_gather(rows, src, dst)

    def on_reorder(self, rows: torch.Tensor) -> None:
        for store in (self.pool_keys, self.pool_values, self.labels):
            for layer_idx, tensor in list(store.items()):
                store[layer_idx] = tensor.index_select(0, rows.to(tensor.device))
        self._read = {}
        super().on_reorder(rows)

    def on_restart(self) -> None:
        super().on_restart()
        self.pool_keys, self.pool_values, self.labels, self.fill = {}, {}, {}, {}
        self._route, self._read = {}, {}

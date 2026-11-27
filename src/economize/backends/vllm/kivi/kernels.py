"""Triton kernels of KIVI on vLLM's compact paged cache (cell layout in :mod:`.layout`).

A request's tokens live in two places. The pages hold the packed form of every token below its quantization
frontiers (keys below ``kf``, values below ``vf``). A per-request ring of ``C`` full-precision slots
(``[max_num_seqs, kv_heads, C, 2, D]``, slot ``p % C`` for position ``p``) holds the most recent tokens, which KIVI
keeps in full precision. A small int32 state ``[max_num_seqs, kv_heads, 2]`` holds ``(kf, vf)``.

* :func:`update_cache` runs first in every layer's forward. On a target pass it moves the frontiers to economize's
  HF positions (``c`` = tokens the request held before the pass): keys to ``(c // R) * R`` and values to ``c - R``,
  quantizing from the ring what crossed them. A prompt pass (``c = 0``) quantizes from the pass's own keys and values
  up to ``(n // R) * R`` and ``n - R`` (``n`` = prompt tokens), which HF does at the end of the prompt. Then it writes
  the pass's keys and values into the ring. A drafter's pass only writes the ring. The arithmetic is
  :func:`economize.techniques.kv_quant.kivi.quantize` on the GPU: fp32 min and max, the range times the fp32
  reciprocal of the level count (what CUDA torch computes for a division by a scalar), rounded to fp16 where fp16
  holds it, correctly rounded division, round half to even, and ``code * scale + zero`` without fused multiply-adds.
* :func:`kivi_attention` is the split kernel of :func:`economize.attention.kivi.kivi_decode_attention` with vLLM's
  varlen query layout: a key below a frontier is dequantized in registers from its cell, a key the cache held before
  the pass is read from the ring, and a key of the pass itself from the pass's tensors. A merge kernel combines the
  splits. The launch follows :func:`economize.attention.kivi.kivi_plan`.

Request rows map to ring rows through ``req_idx`` (vLLM's persistent request index, ``-1`` for a padded row), which
the metadata builder keeps in a persistent buffer, so the kernels replay under CUDA graphs.

Importing this module imports triton.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from ....attention._decode_kernels import _DOT, _accumulate, _online_softmax, _scores
from ....attention._libdevice import ld as _ld
from ....attention.decode import sinks_operand
from ....attention.kivi import kivi_plan
from ....errors import ConfigError
from .layout import CellLayout

__all__ = ["cache_views", "kivi_attention", "tile_map", "update_cache"]

#: Tokens per tile of the value quantization and the ring write.
_TILE = 16
_AUX_DTYPE = {2: torch.float16, 4: torch.float32}


def cache_views(kv_cache: torch.Tensor, layout: CellLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """The byte view and the scale view (fp16 or fp32, :attr:`CellLayout.aux_size`) of one layer's cache
    ``[pages, kv_heads, page_size, cell elements]``.

    Raises:
        ConfigError: The cache is not of that shape, its cell axis is not contiguous, or its cells are not
            ``layout.size`` bytes.
    """
    if kv_cache.dim() != 4 or kv_cache.stride(-1) != 1:
        raise ConfigError(f"economize's KIVI backend needs a [pages, heads, tokens, cell] cache with a contiguous "
                          f"cell, got shape {tuple(kv_cache.shape)} strides {kv_cache.stride()}")
    u8 = kv_cache.view(torch.uint8)
    if u8.shape[-1] != layout.size:
        raise ConfigError(f"cache cells of {u8.shape[-1]} bytes, KIVI's layout has {layout.size}")
    return u8, kv_cache.view(_AUX_DTYPE[layout.aux_size])


def _check_ring(ring: torch.Tensor, state: torch.Tensor, kv_heads: int, layout: CellLayout,
                dtype: torch.dtype) -> None:
    if (ring.dim() != 5 or ring.shape[1] != kv_heads or ring.shape[3] != 2 or ring.shape[4] != layout.head_size
            or ring.dtype != dtype or ring.stride(-1) != 1 or ring.stride(3) != layout.head_size):
        raise ConfigError(f"KIVI ring of shape {tuple(ring.shape)} ({ring.dtype}) does not fit {kv_heads} KV heads "
                          f"of {layout.head_size} channels in {dtype}")
    if tuple(state.shape) != (ring.shape[0], kv_heads, 2) or state.dtype != torch.int32 or not state.is_contiguous():
        raise ConfigError(f"KIVI frontier state of shape {tuple(state.shape)} ({state.dtype}) does not fit the ring")


@triton.jit
def _cells(BT, b, sbt, t, ok, sb, sh, sn, kvh, PAGE: tl.constexpr):
    """Byte offsets of the cells of tokens ``t`` of request ``b`` at KV head ``kvh`` (int64)."""
    page = tl.load(BT + b * sbt + t // PAGE, mask=ok, other=0).to(tl.int64)
    return page * sb + kvh * sh + (t % PAGE).to(tl.int64) * sn


@triton.jit
def _fp16_rounded(x):
    return tl.where(tl.abs(x) <= 65504.0, x.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32), x)


@triton.jit
def _quantized(work, low, high, inv_levels, LEVELS: tl.constexpr):
    """Codes (fp32), scale and zero point of ``work`` given its min ``low`` and max ``high`` (broadcast already)."""
    scale = _fp16_rounded(_ld.mul_rn(high - low, inv_levels))
    zero = _fp16_rounded(low)
    safe = tl.where(scale > 0, scale, 1.0)
    codes = _ld.rint(_ld.div_rn(work - zero, safe))
    return tl.minimum(tl.maximum(codes, 0.0), LEVELS * 1.0), scale, zero


@triton.jit
def _update_kernel(
    K, V, U8, AUX, Ring, State, ReqIdx, BT, QSL, Seq,
    skt, skh, svt, svh, sbt, sb, sh, sn, s_ring_r, s_ring_h, s_ring_c, s_state_r, s_state_h, inv_levels, C,
    QUANTIZE: tl.constexpr, D: tl.constexpr, BITS: tl.constexpr, G: tl.constexpr, VG: tl.constexpr,
    NVG: tl.constexpr, KA: tl.constexpr, R: tl.constexpr, PAGE: tl.constexpr, TILE: tl.constexpr,
    AUXB: tl.constexpr, OFF_KC: tl.constexpr, OFF_VC: tl.constexpr, OFF_VS: tl.constexpr, OFF_VZ: tl.constexpr,
    OFF_KA: tl.constexpr,
):
    PB: tl.constexpr = 8 // BITS
    LEVELS: tl.constexpr = (1 << BITS) - 1
    b = tl.program_id(0)
    kvh = tl.program_id(1).to(tl.int64)
    ri = tl.load(ReqIdx + b)
    q0 = tl.load(QSL + b)
    qlen = tl.load(QSL + b + 1) - q0
    seq = tl.load(Seq + b)
    # a padded row (ri < 0, or the shorter sequences CUDA graph capture fills in) writes nothing
    if (ri >= 0) & (qlen > 0) & (seq >= qlen):
        c = seq - qlen
        d = tl.arange(0, D)
        ring = Ring + ri.to(tl.int64) * s_ring_r + kvh * s_ring_h
        if QUANTIZE:
            st = State + ri.to(tl.int64) * s_state_r + kvh * s_state_h
            prompt = c == 0
            kf_old = tl.where(prompt, 0, tl.load(st))
            vf_old = tl.where(prompt, 0, tl.load(st + 1))
            committed = tl.where(prompt, seq, c)
            kf_new = (committed // R) * R
            vf_new = tl.maximum(committed - R, 0)
            # the ring holds positions from c - C on (a decoding pass); positions below were quantized already
            floor = tl.maximum(c - C, 0)
            kf_lo = tl.maximum(tl.minimum(kf_old, kf_new), tl.cdiv(floor, G) * G)
            vf_lo = tl.maximum(tl.minimum(vf_old, vf_new), floor)
            shift = (d % PB) * BITS
            # keys: per channel over whole groups of G tokens; the group's 2D scale and zero entries are spread
            # over its cells, KA per cell (layout.py)
            e_tok = (d // KA).to(tl.int64) * sn
            e_slot = (d % KA) * AUXB
            z_tok = ((D + d) // KA).to(tl.int64) * sn
            z_slot = ((D + d) % KA) * AUXB
            for s0 in range(kf_lo, kf_new, G):
                t = s0 + tl.arange(0, G)
                if prompt:
                    x = tl.load(K + (q0 + t).to(tl.int64)[:, None] * skt + kvh * skh + d[None, :])
                else:
                    x = tl.load(ring + (t % C).to(tl.int64)[:, None] * s_ring_c + d[None, :])
                work = x.to(tl.float32)
                low = tl.broadcast_to(tl.min(work, 0)[None, :], [G, D])
                high = tl.broadcast_to(tl.max(work, 0)[None, :], [G, D])
                codes, scale, zero = _quantized(work, low, high, inv_levels, LEVELS)
                cell = _cells(BT, b, sbt, t, t >= 0, sb, sh, sn, kvh, PAGE)
                packed = tl.sum(tl.reshape(codes.to(tl.int32) << shift[None, :], [G, D // PB, PB]), 2)
                tl.store(U8 + cell[:, None] + OFF_KC + tl.arange(0, D // PB)[None, :], packed.to(tl.uint8))
                first = _cells(BT, b, sbt, s0, s0 >= 0, sb, sh, sn, kvh, PAGE) + OFF_KA
                tl.store(AUX + (first + e_tok + e_slot) // AUXB,
                         tl.max(scale, 0).to(AUX.dtype.element_ty, fp_downcast_rounding="rtne"))
                tl.store(AUX + (first + z_tok + z_slot) // AUXB,
                         tl.max(zero, 0).to(AUX.dtype.element_ty, fp_downcast_rounding="rtne"))
            # values: per token over groups of VG channels
            j = tl.arange(0, NVG)
            for p0 in range(vf_lo, vf_new, TILE):
                t = p0 + tl.arange(0, TILE)
                ok = t < vf_new
                if prompt:
                    x = tl.load(V + (q0 + t).to(tl.int64)[:, None] * svt + kvh * svh + d[None, :], mask=ok[:, None],
                                other=0)
                else:
                    x = tl.load(ring + (t % C).to(tl.int64)[:, None] * s_ring_c + D + d[None, :], mask=ok[:, None],
                                other=0)
                work = tl.reshape(x.to(tl.float32), [TILE, NVG, VG])
                low = tl.broadcast_to(tl.min(work, 2)[:, :, None], [TILE, NVG, VG])
                high = tl.broadcast_to(tl.max(work, 2)[:, :, None], [TILE, NVG, VG])
                codes, scale, zero = _quantized(work, low, high, inv_levels, LEVELS)
                cell = _cells(BT, b, sbt, t, ok, sb, sh, sn, kvh, PAGE)
                flat = tl.reshape(codes, [TILE, D]).to(tl.int32) << shift[None, :]
                packed = tl.sum(tl.reshape(flat, [TILE, D // PB, PB]), 2)
                tl.store(U8 + cell[:, None] + OFF_VC + tl.arange(0, D // PB)[None, :], packed.to(tl.uint8),
                         mask=ok[:, None])
                aux = cell[:, None] + j[None, :] * AUXB
                tl.store(AUX + (aux + OFF_VS) // AUXB,
                         tl.max(scale, 2).to(AUX.dtype.element_ty, fp_downcast_rounding="rtne"), mask=ok[:, None])
                tl.store(AUX + (aux + OFF_VZ) // AUXB,
                         tl.max(zero, 2).to(AUX.dtype.element_ty, fp_downcast_rounding="rtne"), mask=ok[:, None])
            tl.store(st, kf_new)
            tl.store(st + 1, vf_new)
        # the ring reads above end before c, the writes below start at c, and C >= R + 2 (1 + k) keeps them apart
        tl.debug_barrier()
        for p0 in range(tl.maximum(c, seq - C), seq, TILE):
            t = p0 + tl.arange(0, TILE)
            ok = t < seq
            row = (q0 + t - c).to(tl.int64)
            slot = ring + (t % C).to(tl.int64)[:, None] * s_ring_c + d[None, :]
            k = tl.load(K + row[:, None] * skt + kvh * skh + d[None, :], mask=ok[:, None], other=0)
            v = tl.load(V + row[:, None] * svt + kvh * svh + d[None, :], mask=ok[:, None], other=0)
            tl.store(slot, k.to(Ring.dtype.element_ty), mask=ok[:, None])
            tl.store(slot + D, v.to(Ring.dtype.element_ty), mask=ok[:, None])


def update_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    layout: CellLayout,
    residual_length: int,
    ring: torch.Tensor,
    state: torch.Tensor,
    req_idx: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    quantize: bool,
) -> None:
    """Move the quantization frontiers of a pass (``quantize``, a target pass) and write its keys and values into
    the ring (see the module docstring).

    Args:
        key: The pass's keys ``[tokens, kv_heads, D]`` (vLLM's varlen rows); ``value`` likewise.
        kv_cache: One layer's cache (``[pages, kv_heads, page_size, cell elements]``).
        layout: The cell layout of the layer.
        residual_length: ``R``.
        ring: ``[max_num_seqs, kv_heads, C, 2, D]`` in the keys' dtype.
        state: ``[max_num_seqs, kv_heads, 2]`` int32, the frontiers ``(kf, vf)``.
        req_idx: ``[max_num_seqs]`` int32, the ring row of each request row (``-1``: padding).
        block_table: ``[requests, pages per request]`` int32.
        query_start_loc: ``[requests + 1]`` int32, vLLM's varlen query offsets.
        seq_lens: ``[requests]`` int32, tokens of each request after the pass.
        quantize: Whether the pass is the target model's (moves the frontiers).

    Raises:
        ConfigError: The tensors do not fit the layout.
    """
    u8, aux = cache_views(kv_cache, layout)
    page, kv_heads = u8.shape[2], u8.shape[1]
    if page % layout.group_size:
        raise ConfigError(f"KIVI needs pages of whole key groups: {page} tokens per page, groups of "
                          f"{layout.group_size}")
    _check_ring(ring, state, kv_heads, layout, key.dtype)
    requests = seq_lens.shape[0]
    if requests == 0:
        return
    if requests > req_idx.shape[0]:
        raise ConfigError(f"{requests} request rows, KIVI's request index holds {req_idx.shape[0]}")
    inv_levels = float(np.float32(1.0) / np.float32(2**layout.bits - 1))
    with torch.cuda.device(key.device):
        _update_kernel[(requests, kv_heads)](
            key, value, u8, aux, ring, state, req_idx, block_table, query_start_loc, seq_lens,
            key.stride(0), key.stride(1), value.stride(0), value.stride(1), block_table.stride(0),
            u8.stride(0), u8.stride(1), u8.stride(2), ring.stride(0), ring.stride(1), ring.stride(2),
            state.stride(0), state.stride(1), inv_levels, ring.shape[2],
            QUANTIZE=quantize, D=layout.head_size, BITS=layout.bits, G=layout.group_size, VG=layout.value_group,
            NVG=layout.value_groups, KA=layout.key_aux, R=residual_length, PAGE=page, TILE=_TILE,
            AUXB=layout.aux_size, OFF_KC=layout.off_kc, OFF_VC=layout.off_vc, OFF_VS=layout.off_vs,
            OFF_VZ=layout.off_vz, OFF_KA=layout.off_ka, num_warps=4,
        )


@triton.jit
def _dequant(code, scale, zero):
    return _ld.add_rn(_ld.mul_rn(code.to(tl.float32), scale.to(tl.float32)), zero.to(tl.float32))


@triton.jit
def _program(Map, ReqIdx, QSL, Seq, pid, m_tiles, kv_heads, MAPPED: tl.constexpr):
    """The request, row tile and KV head of program ``pid``, the request's ring row, its query offset and length
    (0 for a padded row) and its tokens after the pass."""
    if MAPPED:
        entry = pid // kv_heads
        kvh = pid % kv_heads
        b = tl.load(Map + 2 * entry)
        tile = tl.load(Map + 2 * entry + 1)
    else:
        tile = pid % m_tiles
        kvh = (pid // m_tiles) % kv_heads
        b = pid // (m_tiles * kv_heads)
    ri = tl.load(ReqIdx + b)
    q_start = tl.load(QSL + b)
    seq = tl.load(Seq + b)
    qlen_raw = tl.load(QSL + b + 1) - q_start
    qlen = tl.where((ri >= 0) & (seq >= qlen_raw), qlen_raw, 0)
    return b, tile, kvh, ri, q_start, qlen, seq


@triton.jit
def _attention_kernel(
    Q, K, V, U8, AUX, Ring, State, ReqIdx, BT, QSL, Seq, Map, PartO, PartM, PartL,
    sqt, sqh, sqd, skt, skh, svt, svh, sbt, sb, sh, sn, s_ring_r, s_ring_h, s_ring_c, s_state_r, s_state_h,
    keys, kv_heads, m_tiles, splits, qk_scale, softcap, C,
    GROUPS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_LEN: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr, IEEE: tl.constexpr, DOT_DTYPE: tl.constexpr, BITS: tl.constexpr, G: tl.constexpr,
    VG: tl.constexpr, KA: tl.constexpr, PAGE: tl.constexpr, AUXB: tl.constexpr, OFF_KC: tl.constexpr,
    OFF_VC: tl.constexpr, OFF_VS: tl.constexpr, OFF_VZ: tl.constexpr, OFF_KA: tl.constexpr, MAPPED: tl.constexpr,
):
    PB: tl.constexpr = 8 // BITS
    LEVELS: tl.constexpr = (1 << BITS) - 1
    pid = tl.program_id(0)
    split = tl.program_id(1)
    b, tile, kvh, ri, q_start, qlen, seq = _program(Map, ReqIdx, QSL, Seq, pid, m_tiles, kv_heads, MAPPED)
    kvh = kvh.to(tl.int64)
    ctx = seq - qlen
    # a request's rows are its (head of the group, query) pairs, GROUPS * qlen of them
    qb = tl.maximum(qlen, 1)
    r = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = r < GROUPS * qlen
    g = r // qb
    qi = r % qb
    h = kvh * GROUPS + g
    d = tl.arange(0, D)
    shift = (d % PB) * BITS

    q_ptr = Q + (q_start + qi).to(tl.int64)[:, None] * sqt + h[:, None] * sqh + d[None, :] * sqd
    q = tl.load(q_ptr, mask=row_ok[:, None], other=0.0).to(DOT_DTYPE)
    ok = ri >= 0
    st = State + tl.maximum(ri, 0).to(tl.int64) * s_state_r + kvh * s_state_h
    kf = tl.load(st, mask=ok, other=0)
    vf = tl.load(st + 1, mask=ok, other=0)
    ring = Ring + tl.maximum(ri, 0).to(tl.int64) * s_ring_r + kvh * s_ring_h
    k_s = (d // KA).to(tl.int64)[None, :] * sn + ((d % KA) * AUXB)[None, :]
    k_z = ((D + d) // KA).to(tl.int64)[None, :] * sn + (((D + d) % KA) * AUXB)[None, :]
    v_s = ((d // VG) * AUXB)[None, :]

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    start = split * SPLIT_LEN
    for n0 in range(0, SPLIT_LEN, BLOCK_N):
        offs = start + n0 + tl.arange(0, BLOCK_N)
        live = (offs < keys) & (offs < seq)
        vis = row_ok[:, None] & live[None, :] & (offs[None, :] <= ctx + qi[:, None])
        if tl.max(vis.to(tl.int32)) > 0:
            new = live & (offs >= ctx)
            old = live & (offs < ctx)
            k_code = old & (offs < kf)
            v_code = old & (offs < vf)
            k_ring = old & (offs >= kf)
            v_ring = old & (offs >= vf)
            cell = _cells(BT, b, sbt, offs, k_code | v_code, sb, sh, sn, kvh, PAGE)
            row = (q_start + offs - ctx).to(tl.int64)
            slot = ring + (offs % C).to(tl.int64)[:, None] * s_ring_c + d[None, :]
            # keys: the pass's own, the ring's, or dequantized codes
            k = tl.load(K + row[:, None] * skt + kvh * skh + d[None, :], mask=new[:, None], other=0).to(DOT_DTYPE)
            if tl.max(k_ring.to(tl.int32)) > 0:
                k = tl.where(k_ring[:, None], tl.load(slot, mask=k_ring[:, None], other=0).to(DOT_DTYPE), k)
            if tl.max(k_code.to(tl.int32)) > 0:
                mask = k_code[:, None]
                byte = tl.load(U8 + cell[:, None] + OFF_KC + (d // PB)[None, :], mask=mask, other=0)
                code = (byte.to(tl.int32) >> shift[None, :]) & LEVELS
                lead = cell[:, None] - (offs % G).to(tl.int64)[:, None] * sn + OFF_KA
                kd = _dequant(code, tl.load(AUX + (lead + k_s) // AUXB, mask=mask, other=0),
                              tl.load(AUX + (lead + k_z) // AUXB, mask=mask, other=0))
                k = tl.where(mask, kd.to(DOT_DTYPE), k)
            s = _scores(q, k, qk_scale, softcap, HAS_SOFTCAP, IEEE)
            p, alpha, m_new, l_i = _online_softmax(s, vis, m_i, l_i)
            # values likewise
            v = tl.load(V + row[:, None] * svt + kvh * svh + d[None, :], mask=new[:, None], other=0).to(DOT_DTYPE)
            if tl.max(v_ring.to(tl.int32)) > 0:
                v = tl.where(v_ring[:, None], tl.load(slot + D, mask=v_ring[:, None], other=0).to(DOT_DTYPE), v)
            if tl.max(v_code.to(tl.int32)) > 0:
                mask_v = v_code[:, None]
                byte_v = tl.load(U8 + cell[:, None] + OFF_VC + (d // PB)[None, :], mask=mask_v, other=0)
                code_v = (byte_v.to(tl.int32) >> shift[None, :]) & LEVELS
                t_aux = cell[:, None] + v_s
                vd = _dequant(code_v, tl.load(AUX + (t_aux + OFF_VS) // AUXB, mask=mask_v, other=0),
                              tl.load(AUX + (t_aux + OFF_VZ) // AUXB, mask=mask_v, other=0))
                v = tl.where(mask_v, vd.to(DOT_DTYPE), v)
            acc = _accumulate(acc, alpha, p, v, IEEE, DOT_DTYPE)
            m_i = m_new

    base = (pid * splits + split) * BLOCK_M
    tl.store(PartM + base + tl.arange(0, BLOCK_M), m_i, mask=row_ok)
    tl.store(PartL + base + tl.arange(0, BLOCK_M), l_i, mask=row_ok)
    o_ptr = PartO + (base + tl.arange(0, BLOCK_M))[:, None] * D + d[None, :]
    tl.store(o_ptr, acc, mask=row_ok[:, None] & (l_i[:, None] > 0))


@triton.jit
def _merge_kernel(
    PartO, PartM, PartL, Out, Sinks, ReqIdx, QSL, Seq, Map,
    sot, soh, sod, kv_heads, m_tiles, splits,
    GROUPS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, HAS_SINKS: tl.constexpr, MAPPED: tl.constexpr,
):
    # economize.attention._decode_kernels._merge_kernel with vLLM's varlen output rows
    pid = tl.program_id(0)
    row = tl.program_id(1)
    _b, tile, kvh, _ri, q_start, qlen, _seq = _program(Map, ReqIdx, QSL, Seq, pid, m_tiles, kv_heads, MAPPED)
    r = tile * BLOCK_M + row
    qb = tl.maximum(qlen, 1)
    if r < GROUPS * qlen:
        g = r // qb
        qi = r % qb
        dv = tl.arange(0, D)
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([D], tl.float32)
        for s in range(splits):
            base = (pid * splits + s) * BLOCK_M + row
            m_s = tl.load(PartM + base)
            l_s = tl.load(PartL + base)
            if l_s > 0:
                o_s = tl.load(PartO + base * D + dv)
                m_new = tl.maximum(m_i, m_s)
                a = tl.math.exp2(m_i - m_new)
                c = tl.math.exp2(m_s - m_new)
                acc = acc * a + o_s * c
                l_i = l_i * a + l_s * c
                m_i = m_new
        h = kvh * GROUPS + g
        if HAS_SINKS:  # the sink's logit joins the denominator (log2 units, like m_i)
            sink = tl.load(Sinks + h).to(tl.float32) * 1.4426950408889634
            m_new = tl.maximum(m_i, sink)
            a = tl.math.exp2(m_i - m_new)
            acc = acc * a
            l_i = l_i * a + tl.math.exp2(sink - m_new)
        out = tl.where(l_i > 0, acc / tl.maximum(l_i, 1e-30), 0.0)
        o_ptr = Out + (q_start + qi).to(tl.int64) * sot + h * soh + dv * sod
        tl.store(o_ptr, out.to(Out.dtype.element_ty))


def tile_map(query_lens: np.ndarray, groups: int, block_m: int) -> np.ndarray:
    """``[entries, 2]`` int32 ``(request, row tile)`` pairs covering the ``groups * query_lens[b]`` rows of every
    request (a batch with prompts, where most requests have far fewer rows than the longest)."""
    tiles = -(-(groups * query_lens.astype(np.int64)) // block_m)
    requests = np.repeat(np.arange(query_lens.shape[0], dtype=np.int64), tiles)
    starts = np.repeat(np.cumsum(tiles) - tiles, tiles)
    return np.stack([requests, np.arange(requests.shape[0], dtype=np.int64) - starts], 1).astype(np.int32)


def kivi_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    layout: CellLayout,
    ring: torch.Tensor,
    state: torch.Tensor,
    req_idx: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    max_query_len: int,
    keys: int,
    scale: float,
    out: torch.Tensor,
    query_lens: np.ndarray | None = None,
    softcap: float | None = None,
    sinks: torch.Tensor | None = None,
    tile_cache: dict[tuple[int, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Causal attention of vLLM's varlen ``query`` ``[tokens, Hq, D]`` over KIVI's compact cache, its ring and the
    pass's own ``key`` / ``value`` ``[tokens, kv_heads, D]``, into ``out`` ``[tokens, Hq, D]``.

    Request ``b``'s queries are rows ``query_start_loc[b]:query_start_loc[b + 1]``, the last ``qlen`` of its
    ``seq_lens[b]`` tokens. ``keys`` bounds the key extent the launch is planned for (fixed under CUDA graphs) and
    must cover every ``seq_lens[b]``; ``max_query_len`` bounds the queries of a request. With ``query_lens`` (host
    query lengths, a batch with prompts) only the row tiles requests have are launched; ``tile_cache`` (one dict
    per pass) keeps that tile map on the device for the pass's other layers. Rows of ``out`` beyond
    ``query_start_loc[-1]`` are left as they are.

    Raises:
        ConfigError: The tensors do not fit the layout.
    """
    u8, aux = cache_views(kv_cache, layout)
    tokens, q_heads, head_dim = query.shape
    kv_heads, page = u8.shape[1], u8.shape[2]
    if head_dim != layout.head_size or q_heads % kv_heads:
        raise ConfigError(f"query [{tokens}, {q_heads}, {head_dim}] does not fit a cache of {kv_heads} KV heads of "
                          f"{layout.head_size} channels")
    if query.dtype not in _DOT or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ConfigError(f"KIVI attention takes keys and values in the query's dtype, got {key.dtype} / "
                          f"{value.dtype} / {query.dtype}")
    _check_ring(ring, state, kv_heads, layout, query.dtype)
    batch = seq_lens.shape[0]
    if batch > req_idx.shape[0]:
        raise ConfigError(f"{batch} request rows, KIVI's request index holds {req_idx.shape[0]}")
    groups = q_heads // kv_heads
    rows = groups * max(1, int(max_query_len))
    p = kivi_plan(batch, kv_heads, rows, max(int(keys), 1), head_dim, query.device, query.element_size())
    if query_lens is not None:
        known = None if tile_cache is None else tile_cache.get((groups, p.block_m))
        if known is None:
            known = torch.from_numpy(tile_map(query_lens[:batch], groups, p.block_m)).to(query.device)
            if tile_cache is not None:
                tile_cache[(groups, p.block_m)] = known
        mapped = known
        programs = known.shape[0] * kv_heads
    else:
        mapped = req_idx
        programs = batch * kv_heads * p.m_tiles
    if programs == 0:
        return out
    part_o = torch.empty(programs * p.splits * p.block_m * head_dim, device=query.device, dtype=torch.float32)
    part_m = torch.empty(programs * p.splits * p.block_m, device=query.device, dtype=torch.float32)
    part_l = torch.empty_like(part_m)
    sink_logits = sinks_operand(sinks, q_heads)
    with torch.cuda.device(query.device):
        _attention_kernel[(programs, p.splits)](
            query, key, value, u8, aux, ring, state, req_idx, block_table, query_start_loc, seq_lens, mapped,
            part_o, part_m, part_l,
            *query.stride(), key.stride(0), key.stride(1), value.stride(0), value.stride(1), block_table.stride(0),
            u8.stride(0), u8.stride(1), u8.stride(2), ring.stride(0), ring.stride(1), ring.stride(2),
            state.stride(0), state.stride(1),
            keys, kv_heads, p.m_tiles, p.splits, float(scale), float(softcap or 1.0), ring.shape[2],
            GROUPS=groups, D=head_dim, BLOCK_M=p.block_m, BLOCK_N=p.block_n, SPLIT_LEN=p.split_len,
            HAS_SOFTCAP=softcap is not None, IEEE=query.dtype == torch.float32, DOT_DTYPE=_DOT[query.dtype],
            BITS=layout.bits, G=layout.group_size, VG=layout.value_group, KA=layout.key_aux, PAGE=page,
            AUXB=layout.aux_size, OFF_KC=layout.off_kc, OFF_VC=layout.off_vc, OFF_VS=layout.off_vs,
            OFF_VZ=layout.off_vz, OFF_KA=layout.off_ka, MAPPED=query_lens is not None,
            num_warps=4 if head_dim <= 256 else 8, num_stages=1,
        )
        _merge_kernel[(programs, p.block_m)](
            part_o, part_m, part_l, out, part_m if sink_logits is None else sink_logits, req_idx, query_start_loc,
            seq_lens, mapped, *out.stride(), kv_heads, p.m_tiles, p.splits,
            GROUPS=groups, D=head_dim, BLOCK_M=p.block_m, HAS_SINKS=sink_logits is not None,
            MAPPED=query_lens is not None, num_warps=4,
        )
    return out

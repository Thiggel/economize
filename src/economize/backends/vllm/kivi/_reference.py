"""The torch definition of KIVI's compact vLLM cache, which the Triton kernels are tested against (no vLLM, no
triton; private, used only by the tests).

It mirrors :mod:`.kernels` for one request: :func:`frontiers` gives the quantization frontiers after a pass,
:func:`encode` the cells of the tokens below them (:mod:`.layout`), :func:`decode` the dequantized keys and values
those cells hold, and :func:`visible` the keys and values attention reads (dequantized below the frontiers, full
precision above). The arithmetic is :func:`economize.techniques.kv_quant.kivi.quantize`, the packing
:func:`economize.attention.kivi.pack_codes`.
"""

from __future__ import annotations

import torch

from ....attention.kivi import pack_codes, unpack_codes
from ....techniques.kv_quant.kivi import quantize
from .layout import CellLayout

__all__ = ["decode", "encode", "frontiers", "visible"]

_AUX = {2: torch.float16, 4: torch.float32}


def frontiers(committed: int, residual_length: int) -> tuple[int, int]:
    """``(kf, vf)``: keys are quantized below ``kf``, values below ``vf``, once a request has ``committed`` tokens
    (the prompt's length after a prompt pass, the tokens before the pass on a decoding pass)."""
    r = residual_length
    return (committed // r) * r, max(committed - r, 0)


def encode(keys: torch.Tensor, values: torch.Tensor, kf: int, vf: int, layout: CellLayout) -> torch.Tensor:
    """The cells ``[kv_heads, tokens, layout.size]`` (uint8) of ``keys`` / ``values`` ``[tokens, kv_heads, D]``.

    Tokens below ``kf`` hold their key codes and their group's share of the key scales and zero points, tokens
    below ``vf`` their value codes, scales and zero points; every other byte is 0.
    """
    tokens, heads, d = keys.shape
    g, vg, ka, aux_dtype = layout.group_size, layout.value_group, layout.key_aux, _AUX[layout.aux_size]
    cells = torch.zeros(heads, tokens, layout.size, dtype=torch.uint8, device=keys.device)
    k = keys.transpose(0, 1).float()
    v = values.transpose(0, 1).float()
    for s0 in range(0, kf, g):
        codes, scale, zero = quantize(k[:, s0:s0 + g], layout.bits, 1)
        cells[:, s0:s0 + g, layout.off_kc:layout.off_vc] = pack_codes(codes, layout.bits)
        entries = torch.cat([scale[:, 0], zero[:, 0]], 1).to(aux_dtype)  # [heads, 2D]
        padded = torch.zeros(heads, g * ka, dtype=aux_dtype, device=keys.device)
        padded[:, :2 * d] = entries
        raw = padded.view(heads, g, ka).contiguous().view(torch.uint8).view(heads, g, ka * layout.aux_size)
        cells[:, s0:s0 + g, layout.off_ka:layout.end] = raw
    if vf:
        grouped = v[:, :vf].reshape(heads, vf, d // vg, vg)
        codes, scale, zero = quantize(grouped, layout.bits, 3)
        cells[:, :vf, layout.off_vc:layout.off_vs] = pack_codes(codes.reshape(heads, vf, d), layout.bits)
        cells[:, :vf, layout.off_vs:layout.off_vz] = scale[..., 0].to(aux_dtype).contiguous().view(torch.uint8)
        cells[:, :vf, layout.off_vz:layout.off_ka] = zero[..., 0].to(aux_dtype).contiguous().view(torch.uint8)
    return cells


def decode(cells: torch.Tensor, kf: int, vf: int, layout: CellLayout,
           dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The dequantized keys ``[kv_heads, kf, D]`` and values ``[kv_heads, vf, D]`` (``dtype``) of ``cells``
    ``[kv_heads, tokens, layout.size]``."""
    heads, d = cells.shape[0], layout.head_size
    g, vg, ka, aux_dtype = layout.group_size, layout.value_group, layout.key_aux, _AUX[layout.aux_size]
    k = torch.empty(heads, kf, d, dtype=torch.float32, device=cells.device)
    for s0 in range(0, kf, g):
        codes = unpack_codes(cells[:, s0:s0 + g, layout.off_kc:layout.off_vc].contiguous(), layout.bits).float()
        raw = cells[:, s0:s0 + g, layout.off_ka:layout.end].contiguous().view(aux_dtype).reshape(heads, g * ka)
        scale, zero = raw[:, :d].float(), raw[:, d:2 * d].float()
        k[:, s0:s0 + g] = codes * scale[:, None] + zero[:, None]
    codes = unpack_codes(cells[:, :vf, layout.off_vc:layout.off_vs].contiguous(), layout.bits).float()
    scale = cells[:, :vf, layout.off_vs:layout.off_vz].contiguous().view(aux_dtype).float()
    zero = cells[:, :vf, layout.off_vz:layout.off_ka].contiguous().view(aux_dtype).float()
    v = codes.reshape(heads, vf, d // vg, vg) * scale[..., None] + zero[..., None]
    return k.to(dtype), v.reshape(heads, vf, d).to(dtype)


def visible(keys: torch.Tensor, values: torch.Tensor, kf: int, vf: int,
            layout: CellLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """The keys and values ``[tokens, kv_heads, D]`` attention reads: :func:`decode` of :func:`encode` below the
    frontiers, ``keys`` / ``values`` above."""
    k_deq, v_deq = decode(encode(keys, values, kf, vf, layout), kf, vf, layout, keys.dtype)
    k, v = keys.clone(), values.clone()
    k[:kf] = k_deq.transpose(0, 1)
    v[:vf] = v_deq.transpose(0, 1)
    return k, v

"""The Triton kernels of :mod:`economize.kernels`. Importing this module imports triton; the public modules import it
on the first launch only, so that ``import economize`` does not need triton.

Every kernel rounds each intermediate result to the dtype the reference ``transformers`` code rounds it to, and it
uses ``*_rn`` intrinsics wherever the compiler could otherwise contract a product and a sum into one FMA.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import libdevice as _ld
except ImportError:  # older triton
    from triton.language.extra import libdevice as _ld

#: Weight modes of :func:`_rms_norm_kernel` (constexpr values).
WEIGHT_NONE, WEIGHT_SCALE, WEIGHT_ONE_PLUS = 0, 1, 2


@triton.jit
def _rms_norm_kernel(
    X, W, Y, stride_x, stride_y, n_cols, inv_n, eps,
    BLOCK: tl.constexpr, WEIGHT: tl.constexpr, CAST_BEFORE_WEIGHT: tl.constexpr,
):  # fmt: skip
    """One row per program: ``y = x * rsqrt(mean(x^2) + eps)`` in float32, then the weight.

    ``CAST_BEFORE_WEIGHT`` rounds the normalized row to the output dtype before the weight product (Llama/Qwen);
    otherwise the weight product is in float32 and only the result is rounded (Gemma).
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    inside = cols < n_cols
    x = tl.load(X + row * stride_x + cols, mask=inside, other=0.0).to(tl.float32)
    mean_sq = _ld.mul_rn(tl.sum(_ld.mul_rn(x, x), 0), inv_n)
    y = _ld.mul_rn(x, _ld.rsqrt(_ld.add_rn(mean_sq, eps)))
    if WEIGHT != 0:
        w = tl.load(W + cols, mask=inside, other=0.0).to(tl.float32)
        if WEIGHT == 2:
            w = _ld.add_rn(w, 1.0)
        if CAST_BEFORE_WEIGHT:
            y = y.to(Y.dtype.element_ty).to(tl.float32)
        y = _ld.mul_rn(y, w)
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=inside)


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, mode: int, cast_before_weight: bool
) -> torch.Tensor:
    """Launch :func:`_rms_norm_kernel` over the rows of ``x`` (any leading shape, unit-stride last dimension)."""
    n = x.shape[-1]
    rows = x.reshape(-1, n)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    flat = out.view(-1, n)
    block = triton.next_power_of_2(n)
    warps = 1 if block <= 512 else 4 if block <= 4096 else 8
    _rms_norm_kernel[(rows.shape[0],)](
        rows, weight if weight is not None else rows, flat, rows.stride(0), flat.stride(0), n, 1.0 / n, eps,
        BLOCK=block, WEIGHT=mode, CAST_BEFORE_WEIGHT=cast_before_weight, num_warps=warps,
    )  # fmt: skip
    return out


@triton.jit
def _rope_kernel(
    X, COS, SIN, Y, size1, size2,
    sx0, sx1, sx2, sc0, sc1, sc2, ss0, ss1, ss2, sy0, sy1, sy2,
    HALF: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """``x * cos + rotate_half(x) * sin`` for one row ``x[i0, i1, i2, :]`` with every product and the sum rounded to
    the dtype of ``x`` (the bf16/fp16 arithmetic of the reference). ``cos``/``sin`` are broadcast by stride 0."""
    pid = tl.program_id(0).to(tl.int64)
    i2 = pid % size2
    i1 = (pid // size2) % size1
    i0 = pid // (size2 * size1)
    cols = tl.arange(0, BLOCK)
    inside = cols < HALF
    x_base = X + i0 * sx0 + i1 * sx1 + i2 * sx2
    c_base = COS + i0 * sc0 + i1 * sc1 + i2 * sc2
    s_base = SIN + i0 * ss0 + i1 * ss1 + i2 * ss2
    dt = Y.dtype.element_ty
    x1 = tl.load(x_base + cols, mask=inside, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + HALF + cols, mask=inside, other=0.0).to(tl.float32)
    c1 = tl.load(c_base + cols, mask=inside, other=0.0).to(tl.float32)
    c2 = tl.load(c_base + HALF + cols, mask=inside, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + cols, mask=inside, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + HALF + cols, mask=inside, other=0.0).to(tl.float32)
    lo = _ld.add_rn(_ld.mul_rn(x1, c1).to(dt).to(tl.float32), _ld.mul_rn(-x2, s1).to(dt).to(tl.float32))
    hi = _ld.add_rn(_ld.mul_rn(x2, c2).to(dt).to(tl.float32), _ld.mul_rn(x1, s2).to(dt).to(tl.float32))
    y_base = Y + i0 * sy0 + i1 * sy1 + i2 * sy2
    tl.store(y_base + cols, lo.to(dt), mask=inside)
    tl.store(y_base + HALF + cols, hi.to(dt), mask=inside)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Launch :func:`_rope_kernel`; ``x`` is 4-D with a unit-stride last dimension, ``cos``/``sin`` are already
    broadcast (expanded) to its shape."""
    out = torch.empty_like(x)
    d0, d1, d2, dim = x.shape
    half = dim // 2
    _rope_kernel[(d0 * d1 * d2,)](
        x, cos, sin, out, d1, d2,
        *x.stride()[:3], *cos.stride()[:3], *sin.stride()[:3], *out.stride()[:3],
        HALF=half, BLOCK=triton.next_power_of_2(half), num_warps=1 if half <= 256 else 2,
    )  # fmt: skip
    return out

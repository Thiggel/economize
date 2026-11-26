"""Fused RMSNorm: one Triton kernel in place of the eight to ten elementwise and reduction kernels that the
``transformers`` norms launch (casts, ``pow``, ``mean``, ``+ eps``, ``rsqrt``, two products, the weight cast).

A norm class is supported through a :class:`NormSpec` in :data:`NORM_KERNELS`, keyed by the class name, which
states how the class applies its weight. :func:`fuse_norm` swaps the ``forward`` of one module instance for the
fused one; models are fused as a whole with :func:`economize.kernels.fuse`.

The fused kernel sums the squares in another order than ``torch.mean``, so the float32 statistic can differ in the
last bit and a bf16 output element can then round to its neighbour. Every other step rounds as the reference does.
The fused forward falls back to the class's own ``forward`` whenever autograd needs the graph, on CPU tensors,
under ``torch.compile`` tracing and for dtypes or widths the kernel does not cover.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from ..registry import Registry

__all__ = ["NORM_KERNELS", "NormSpec", "fuse_norm", "fused_rms_norm", "is_fused", "unfuse_norm"]

#: Marker attribute set on a fused module (its value is the :data:`NORM_KERNELS` name).
FUSED_ATTR = "_economize_fused_norm"
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_WIDTH = 1 << 16
_MODES = {"none": 0, "scale": 1, "one_plus": 2}


@dataclass(frozen=True)
class NormSpec:
    """How one RMSNorm class applies its weight.

    Attributes:
        weight: ``"scale"`` multiplies by ``weight``, ``"one_plus"`` by ``1 + weight`` (Gemma 1-3), ``"none"`` has no
            weight. A class whose instances may lack the weight (Gemma 4's ``with_scale=False``) is handled by the
            ``weight is None`` check, so its spec says ``"scale"``.
        cast_before_weight: Round the normalized row to the input dtype before the weight product, in the
            input dtype (Llama/Qwen: ``weight * x.to(dtype)``). False means the product is in float32 with the
            weight cast up and only the result is rounded (Gemma).
        eps_attr: Name of the epsilon attribute.
        weight_attr: Name of the weight parameter.
    """

    weight: Literal["none", "scale", "one_plus"] = "scale"
    cast_before_weight: bool = False
    eps_attr: str = "eps"
    weight_attr: str = "weight"


#: RMSNorm classes that :func:`economize.kernels.fuse` replaces, by class name. Register a new class with
#: ``NORM_KERNELS.register("MyRMSNorm", NormSpec(...))``; ``tests/unit/test_fused_kernels.py`` checks every entry
#: whose class it can import against the class's own forward.
NORM_KERNELS: Registry[NormSpec] = Registry("RMSNorm kernel", entry_point_group="economize.norm_kernels")

_GEMMA = NormSpec(weight="scale")
_GEMMA_ONE_PLUS = NormSpec(weight="one_plus")
_LLAMA = NormSpec(weight="scale", cast_before_weight=True, eps_attr="variance_epsilon")
NORM_KERNELS.register("Gemma4RMSNorm", _GEMMA)
for _name in ("GemmaRMSNorm", "Gemma2RMSNorm", "Gemma3RMSNorm"):
    NORM_KERNELS.register(_name, _GEMMA_ONE_PLUS)
for _name in ("LlamaRMSNorm", "MistralRMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm"):
    NORM_KERNELS.register(_name, _LLAMA)
# OLMo 2 multiplies the float32 row by the weight and rounds the product
NORM_KERNELS.register("Olmo2RMSNorm", NormSpec(weight="scale", eps_attr="variance_epsilon"))
# economize's own norm (modules/norm.py) follows the Llama recipe with an ``eps`` attribute
NORM_KERNELS.register("RMSNorm", NormSpec(weight="scale", cast_before_weight=True))


def _kernel_applies(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    if not x.is_cuda or x.dtype not in _DTYPES or x.shape[-1] > _MAX_WIDTH or x.numel() == 0:
        return False
    if torch.is_grad_enabled() and (x.requires_grad or (weight is not None and weight.requires_grad)):
        return False
    if weight is not None and (weight.device != x.device or weight.dim() != 1 or not weight.is_contiguous()):
        return False
    if torch.compiler.is_compiling():
        return False
    return x.stride(-1) == 1


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, spec: NormSpec = _GEMMA) -> torch.Tensor:
    """RMSNorm of ``x`` over its last dimension by the fused kernel, applying ``weight`` as ``spec`` says.

    ``x`` must be a CUDA tensor in bf16, fp16 or fp32. With ``spec.cast_before_weight`` the weight must have the
    dtype of ``x`` (the reference would otherwise promote the output); the caller checks this.
    """
    from . import _triton

    if not x.is_contiguous():
        x = x.contiguous()
    mode = _MODES[spec.weight] if weight is not None else 0
    return _triton.rms_norm(x, weight, float(eps), mode, spec.cast_before_weight)


def _fused_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    spec: NormSpec = NORM_KERNELS.get(getattr(self, FUSED_ATTR))
    weight = getattr(self, spec.weight_attr, None) if spec.weight != "none" else None
    if _kernel_applies(hidden_states, weight) and (
        not spec.cast_before_weight or weight is None or weight.dtype == hidden_states.dtype
    ):
        return fused_rms_norm(hidden_states, weight, getattr(self, spec.eps_attr), spec)
    return type(self).forward(self, hidden_states)


def is_fused(module: nn.Module) -> bool:
    """Whether :func:`fuse_norm` replaced the forward of ``module``."""
    return FUSED_ATTR in module.__dict__


def fuse_norm(module: nn.Module) -> bool:
    """Run ``module`` (an instance of a class in :data:`NORM_KERNELS`) on the fused kernel.

    The swap is per instance: other instances of the class, and the class itself, are unchanged. ``copy.deepcopy``
    rebinds the fused forward to the copy, so copies stay fused. Returns whether the module was fused by this call.
    """
    name = type(module).__name__
    if is_fused(module) or name not in NORM_KERNELS:
        return False
    setattr(module, FUSED_ATTR, name)
    module.forward = types.MethodType(_fused_forward, module)
    return True


def unfuse_norm(module: nn.Module) -> bool:
    """Undo :func:`fuse_norm`. Returns whether ``module`` was fused."""
    if not is_fused(module):
        return False
    del module.__dict__[FUSED_ATTR]
    module.__dict__.pop("forward", None)
    return True

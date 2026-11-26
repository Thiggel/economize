"""Fused rotary embedding: one Triton kernel per tensor in place of the six kernels of the ``transformers``
``apply_rotary_pos_emb`` (two slices, ``neg``, ``cat``, two products and a sum).

The kernel rounds both products and the sum to the dtype of the input, exactly as the reference bf16/fp16
arithmetic does, and its output is bitwise equal to the reference (``tests/unit/test_fused_kernels.py``).

``transformers`` modeling files call the module-level function ``apply_rotary_pos_emb`` from their attention
forward, so the only hook is that module global. :func:`install_rope` replaces it in the modeling modules listed in
:data:`ROPE_SITES` (process-wide, like :func:`economize.attention.install`, and reversible with
:func:`uninstall_rope`). The replacement falls back to the original whenever autograd needs the graph, on CPU, under
``torch.compile`` tracing and whenever the dtypes of ``x``, ``cos`` and ``sin`` differ (where the reference would
promote).
"""

from __future__ import annotations

import functools
import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ..registry import Registry

__all__ = ["ROPE_SITES", "RopeSite", "fused_rope", "install_rope", "installed_rope_sites", "uninstall_rope"]

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
#: Attribute of a replacement function that holds the function it replaced.
_ORIGINAL = "__economize_original__"


@dataclass(frozen=True)
class RopeSite:
    """A ``transformers`` modeling module whose ``apply_rotary_pos_emb`` can be replaced.

    Attributes:
        module: Import path of the modeling module.
        signature: ``"single"`` for ``f(x, cos, sin, unsqueeze_dim=1) -> x`` (Gemma 4), ``"pair"`` for
            ``f(q, k, cos, sin, position_ids=None, unsqueeze_dim=1) -> (q, k)`` (Llama and most others). Both
            compute ``x * cos + rotate_half(x) * sin`` with ``cos``/``sin`` unsqueezed at ``unsqueeze_dim``.
        attribute: Name of the function in that module.
    """

    module: str
    signature: Literal["single", "pair"] = "pair"
    attribute: str = "apply_rotary_pos_emb"


#: Modeling modules whose rotary function :func:`install_rope` replaces, by model type.
ROPE_SITES: Registry[RopeSite] = Registry("rotary embedding site", entry_point_group="economize.rope_sites")
ROPE_SITES.register("gemma4", RopeSite("transformers.models.gemma4.modeling_gemma4", "single"))
for _family in ("llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3"):
    ROPE_SITES.register(_family, RopeSite(f"transformers.models.{_family}.modeling_{_family}"))


def _kernel_applies(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> bool:
    if not x.is_cuda or x.dim() != 4 or x.dtype not in _DTYPES or x.numel() == 0:
        return False
    if cos.dtype != x.dtype or sin.dtype != x.dtype or cos.dim() != 3 or sin.dim() != 3:
        return False
    if x.shape[-1] % 2 or x.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return False
    if unsqueeze_dim not in (1, 2, -2, -3):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or cos.requires_grad or sin.requires_grad):
        return False
    return not torch.compiler.is_compiling()


def fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    """``x * cos + rotate_half(x) * sin`` for a 4-D CUDA ``x`` and 3-D ``cos``/``sin`` of the dtype of ``x``,
    unsqueezed at ``unsqueeze_dim`` and broadcast to ``x`` (the ``transformers`` convention)."""
    from . import _triton

    cos = cos.unsqueeze(unsqueeze_dim).expand_as(x)
    sin = sin.unsqueeze(unsqueeze_dim).expand_as(x)
    return _triton.rope(x, cos, sin)


def _single(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> Any:
        if _kernel_applies(x, cos, sin, unsqueeze_dim):
            return fused_rope(x, cos, sin, unsqueeze_dim)
        return original(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    return apply_rotary_pos_emb


def _pair(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def apply_rotary_pos_emb(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Any:
        unsqueeze_dim = kwargs.get("unsqueeze_dim", args[1] if len(args) > 1 else 1)
        if (
            isinstance(unsqueeze_dim, int)
            and _kernel_applies(q, cos, sin, unsqueeze_dim)
            and _kernel_applies(k, cos, sin, unsqueeze_dim)
        ):
            return fused_rope(q, cos, sin, unsqueeze_dim), fused_rope(k, cos, sin, unsqueeze_dim)
        return original(q, k, cos, sin, *args, **kwargs)

    return apply_rotary_pos_emb


def install_rope(names: list[str] | None = None) -> list[str]:
    """Replace ``apply_rotary_pos_emb`` in the modeling modules of :data:`ROPE_SITES` (all, or ``names``).

    Idempotent. Sites whose module cannot be imported (an older ``transformers``) or lacks the function are
    skipped. Returns the names now installed by this call.
    """
    done = []
    for name in names if names is not None else ROPE_SITES.names():
        site = ROPE_SITES.get(name)
        try:
            module = importlib.import_module(site.module)
        except ImportError:
            continue
        current = getattr(module, site.attribute, None)
        if current is None or hasattr(current, _ORIGINAL):
            continue
        wrapper = (_single if site.signature == "single" else _pair)(current)
        setattr(wrapper, _ORIGINAL, current)
        setattr(module, site.attribute, wrapper)
        done.append(name)
    return done


def installed_rope_sites() -> list[str]:
    """Names of the :data:`ROPE_SITES` whose function is currently replaced."""
    out = []
    for name in ROPE_SITES.names():
        site = ROPE_SITES.get(name)
        module = sys.modules.get(site.module)
        if module is not None and hasattr(getattr(module, site.attribute, None), _ORIGINAL):
            out.append(name)
    return out


def uninstall_rope(names: list[str] | None = None) -> list[str]:
    """Restore the original ``apply_rotary_pos_emb`` (all sites, or ``names``). Returns the names restored."""
    done = []
    for name in names if names is not None else ROPE_SITES.names():
        site = ROPE_SITES.get(name)
        module = sys.modules.get(site.module)
        current = getattr(module, site.attribute, None) if module is not None else None
        if current is not None and hasattr(current, _ORIGINAL):
            setattr(module, site.attribute, getattr(current, _ORIGINAL))
            done.append(name)
    return done

"""Fused decode kernels for the elementwise parts of a ``transformers`` decoder layer.

At batch size 1 a decode step is bound by the weight reads of the linear layers, and the small kernels between them
(RMSNorm, rotary embedding) cost a fixed time each. Gemma 4 31B launches about 90 kernels per layer, of which the
seven RMSNorms and the two rotary embeddings make up about 75; on an A100 they add 12 ms to a 39 ms step even inside
a CUDA graph. :func:`fuse` replaces them by one Triton kernel each:

* :mod:`.norm`: per-instance ``forward`` swap of every RMSNorm module whose class is in :data:`NORM_KERNELS`;
* :mod:`.rope`: the ``apply_rotary_pos_emb`` of the modeling modules in :data:`ROPE_SITES` (bitwise equal).

Both fall back to the reference code under autograd, on CPU and under ``torch.compile``, so training and the CPU
tests run the unchanged ``transformers`` code. New norm classes and rotary sites are added by registering a
:class:`NormSpec` or a :class:`RopeSite`.

Example:
    >>> model = economize.attach(base, checkpoint)
    >>> economize.kernels.fuse(model)  # before the first decode, so that the CUDA graphs capture the fused kernels
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import nn

from .norm import NORM_KERNELS, NormSpec, fuse_norm, fused_rms_norm, is_fused, unfuse_norm
from .rope import ROPE_SITES, RopeSite, fused_rope, install_rope, installed_rope_sites, uninstall_rope

__all__ = [
    "NORM_KERNELS",
    "ROPE_SITES",
    "FuseReport",
    "NormSpec",
    "RopeSite",
    "fuse",
    "fused_rms_norm",
    "fused_rope",
    "install_rope",
    "installed_rope_sites",
    "is_fused",
    "unfuse",
    "uninstall_rope",
]


@dataclass
class FuseReport:
    """What :func:`fuse` changed.

    Attributes:
        norms: Number of norm modules fused per class name.
        rope_sites: Rotary sites installed (all registered sites whose module imports).
    """

    norms: dict[str, int] = field(default_factory=dict)
    rope_sites: list[str] = field(default_factory=list)


def fuse(model: nn.Module, *, norms: bool = True, rope: bool = True) -> FuseReport:
    """Run the RMSNorms of ``model`` and the rotary embedding of its modeling module on fused kernels.

    Call it on the base model or on the model :func:`economize.attach` returns, before the first decode (CUDA graphs
    captured earlier keep the kernels they captured). Modules added later (deep copies of fused modules excepted)
    are not fused. Idempotent.

    Args:
        model: Any module; all its submodules are visited.
        norms: Fuse the norm modules.
        rope: Install the fused rotary embedding (process-wide, see :func:`install_rope`).
    """
    report = FuseReport()
    if norms:
        for module in model.modules():
            if fuse_norm(module):
                name = type(module).__name__
                report.norms[name] = report.norms.get(name, 0) + 1
    if rope:
        install_rope()
        report.rope_sites = installed_rope_sites()
    return report


def unfuse(model: nn.Module, *, rope: bool = True) -> int:
    """Undo :func:`fuse` on ``model`` (and, with ``rope``, restore every rotary site process-wide). Returns the
    number of norm modules restored."""
    restored = sum(unfuse_norm(module) for module in model.modules())
    if rope:
        uninstall_rope()
    return restored

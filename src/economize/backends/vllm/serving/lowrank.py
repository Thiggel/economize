"""``lowrank``: factored linear maps on vLLM, through the ``lowrank`` section of economize's linear method.

=================================  ==============================================================================
economize                          vLLM 0.30 with economize's plugin
=================================  ==============================================================================
``LowRankLinear`` ``up(down(x))``  the map's tensors ``<name>.lowrank_down`` ``[r, in]``, ``<name>.lowrank_up``
                                   ``[out, r]`` and ``<name>.bias`` in the served checkpoint, its rank in the
                                   ``quantization_config`` ``{"quant_method": "economize", "lowrank": {"ranks":
                                   {HF module name: r}}}``; vLLM's fused maps (``qkv_proj``, ``gate_up_proj``)
                                   hold factored and dense shards side by side, each with its own rank
maps ``lowrank`` keeps dense       ``<name>.weight`` as in the plain checkpoint
tensor parallelism                 column-parallel layers split ``up`` by output rows, row-parallel layers split
                                   ``down`` by input columns (the partial sums are reduced as for a dense map)
=================================  ==============================================================================

The factored layers compute ``x @ down^T`` and then ``. @ up^T``, so the memory of the factors and their FLOPs are
what vLLM runs. With ``teal`` the thresholds of the two factors become the layer's input and latent thresholds
(:mod:`economize.backends.vllm.serving.teal`), and passes of at most 16 rows run TEAL's sparse GEMV on both.

The factors are never multiplied back into a dense map. ``lowrank`` is therefore refused next to a technique that
needs the target's linear maps in vLLM's plain layout
(:meth:`~economize.backends.vllm.serving.base.VllmTechnique.needs_dense_linears`: a compressed-tensors base, since
vLLM loads one quantization method per model, or a ``lora`` jump drafter), and for a map whose factors are not
plain ``nn.Linear`` maps or that belongs to an MoE expert (vLLM's fused MoE layers have no linear method; leave the
experts out with ``exclude``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from ....core.technique import Technique
from ...exporters import UnsupportedBackendError
from .base import PlanBuilder, Role, Support, VllmTechnique, adapter_for, register_vllm_technique

if TYPE_CHECKING:
    from ....techniques.lowrank.module import LowRankLinear

__all__ = ["LowRankVllm", "dense_reasons", "factored_modules"]

#: The section of economize's linear method that holds the ranks.
SECTION = "lowrank"


def _servable(name: str, module: nn.Module) -> bool:
    """Whether vLLM can serve ``module`` factored: plain ``nn.Linear`` factors, outside the MoE experts."""
    plain = all(type(getattr(module, factor, None)) is nn.Linear for factor in ("down", "up"))
    return plain and ".experts." not in f".{name}."


def dense_reasons(builder: PlanBuilder) -> list[str]:
    """Why the other techniques of ``builder`` need the target's maps dense, which ``lowrank`` refuses (empty: none)."""
    reasons = []
    for name, technique in builder.techniques.items():
        if name == LowRankVllm.technique:
            continue
        reason = adapter_for(name).needs_dense_linears(technique, builder)
        if reason:
            reasons.append(reason)
    return reasons


def _lowrank_modules(builder: PlanBuilder) -> dict[str, LowRankLinear]:
    from ....techniques.lowrank.module import LowRankLinear
    from .weights import dense_modules

    return {name: module for name, module in dense_modules(builder.base).items() if isinstance(module, LowRankLinear)}


def factored_modules(builder: PlanBuilder) -> dict[str, LowRankLinear]:
    """The ``LowRankLinear`` modules that vLLM serves factored, by module name (outermost only).

    Empty when ``lowrank`` is not attached. :meth:`LowRankVllm.check` refuses every plan in which a factored map
    could not be served this way.
    """
    if LowRankVllm.technique not in builder.techniques:
        return {}
    return {name: module for name, module in _lowrank_modules(builder).items() if _servable(name, module)}


@register_vllm_technique
class LowRankVllm(VllmTechnique):
    """``lowrank``: the factors as economize's factored linear layers."""

    technique = "lowrank"
    role = Role.WEIGHTS
    support = Support.PLUGIN
    reason = ("economize's linear method: each factored map runs x @ down^T @ up^T on its two factors (fused maps "
              "hold factored and dense shards side by side)")

    def check(self, technique: Technique, builder: PlanBuilder) -> None:
        """Refuse a plan in which a factored map would have to be multiplied out.

        Raises:
            UnsupportedBackendError: Another technique needs the target's maps dense (:func:`dense_reasons`), or a
                factored map has wrapped factors or belongs to an MoE expert.
        """
        super().check(technique, builder)
        reasons = dense_reasons(builder)
        if reasons:
            raise UnsupportedBackendError(
                f"lowrank on vLLM keeps its factors in economize's linear method, but {'; '.join(reasons)}, and "
                "vLLM loads one linear method per model: the factors would be multiplied out and the saving lost. "
                "Serve lowrank without that technique, or run the combination with the transformers backend")
        for name, module in _lowrank_modules(builder).items():
            if ".experts." in f".{name}.":
                raise UnsupportedBackendError(
                    f"{name} is a factored MoE expert map; vLLM's fused MoE layers have no linear method, so it "
                    "would be multiplied out: leave the experts out of lowrank (exclude=('*.experts.*',))")
            if not _servable(name, module):
                kinds = ", ".join(type(getattr(module, f, None)).__name__ for f in ("down", "up"))
                raise UnsupportedBackendError(
                    f"{name} has wrapped factors ({kinds}); economize's vLLM linear method serves plain nn.Linear "
                    "factors only, and multiplying them out would lose the saving")

    def contribute(self, technique: Technique, builder: PlanBuilder) -> None:
        from .weights import _dense_dtype

        builder.rewrite_base = True
        modules = factored_modules(builder)
        dtype = _dense_dtype(builder.base)
        for name, module in modules.items():
            tensors = {"lowrank_down": module.down.weight, "lowrank_up": module.up.weight}
            if module.up.bias is not None:
                tensors["bias"] = module.up.bias
            builder.plugin_tensors[name] = {key: value.detach().to(dtype) for key, value in tensors.items()}
        builder.add_linear_section(SECTION, {"ranks": {name: int(module.rank) for name, module in modules.items()}},
                                   owner=self.technique)
        params = sum(module.rank * (module.in_features + module.out_features) for module in modules.values())
        dense = sum(module.in_features * module.out_features for module in modules.values())
        builder.note(self.technique, f"{len(modules)} maps served factored ({params / dense:.0%} of their dense "
                                     "parameters); the written checkpoint loads in vLLM with economize's "
                                     "plugin only")

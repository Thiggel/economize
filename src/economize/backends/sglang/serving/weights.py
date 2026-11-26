"""Weight techniques on SGLang: the base checkpoint economize writes for vLLM, which SGLang loads as well.

SGLang reads compressed-tensors checkpoints (its wNa16 Marlin and fp8 kernels) and plain dense checkpoints, the two
formats the vLLM weight writers produce. Each adapter here therefore delegates its checks and plan entries to the
matching vLLM adapter (:mod:`economize.backends.vllm.serving.weights`) and rewords its refusals for SGLang.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

from ....core.metadata import Simulation
from ...exporters import UnsupportedBackendError
from ...vllm.serving.base import Configured, VllmTechnique
from ...vllm.serving.weights import DepthPruneVllm, LittleBitVllm, PruneVllm, QuantVllm
from .base import Role, SglangPlanBuilder, SglangTechnique, Support, register_sglang_technique

if TYPE_CHECKING:
    from ....core.technique import Technique
    from ....techniques.quant.config import QuantConfig

__all__ = ["DelegatedSglang", "DepthPruneSglang", "LittleBitSglang", "LowRankSglang", "PruneSglang", "QuantSglang"]


class DelegatedSglang(SglangTechnique):
    """An adapter that serves the checkpoint a vLLM adapter writes (same levels, checks and weight rewrites).

    Subclasses set :attr:`vllm` to the vLLM adapter class. Its refusals are raised again as SGLang refusals, and its
    :attr:`~SglangTechnique.simulation` becomes theirs unless they declare their own: SGLang loads the same
    checkpoint, so it realizes the same savings.
    """

    #: The vLLM adapter whose checkpoint SGLang loads.
    vllm: ClassVar[type[VllmTechnique]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "simulation" not in vars(cls) and "vllm" in vars(cls):
            cls.simulation = cls.vllm.simulation

    def _inner(self) -> VllmTechnique:
        return self.vllm()

    def level(self, technique: Configured) -> Support:
        return self._inner().level(technique)

    def simulation_of(self, technique: Configured) -> Simulation | None:
        if self.simulation is not self.vllm.simulation:  # the subclass declared its own
            return self.simulation
        return self._inner().simulation_of(technique)

    def check(self, technique: Technique, builder: SglangPlanBuilder) -> None:
        super().check(technique, builder)
        try:
            self._inner().check(technique, builder)
        except UnsupportedBackendError as error:
            raise UnsupportedBackendError(f"SGLang loads the checkpoint economize writes for vLLM, and {error}"
                                          ) from error

    def contribute(self, technique: Technique, builder: SglangPlanBuilder) -> None:
        self._inner().contribute(technique, builder)


@register_sglang_technique
class QuantSglang(DelegatedSglang):
    """Quantization: a compressed-tensors checkpoint on SGLang's quantized kernels (W8A8 int8 / fp8 with
    ``activations``, checked like :class:`QuantVllm`)."""

    technique = "quant"
    role = Role.WEIGHTS
    support = Support.NATIVE
    reason = ("backends auto (the default), compressed-tensors, marlin, machete, cutlass and torchao are written in "
              "the compressed-tensors format and run on SGLang's wNa16 Marlin / fp8 kernels; the explicit "
              "backend='fake' reference is served dense")
    vllm = QuantVllm
    #: Formats whose compressed-tensors checkpoint SGLang (0.5.21) cannot load, with the reason. A format SGLang
    #: learns to serve is removed here (or by a subclass).
    unsupported_formats: ClassVar[dict[str, str]] = {
        "nvfp4": "SGLang serves nvfp4 linear layers only as W4A4 on sm100 (CompressedTensorsW4A4Fp4); economize "
                 "writes weight-only NVFP4, which vLLM serves",
        "mxfp4": "SGLang has no mxfp4-pack-quantized scheme for linear layers (only MXFP4 MoE); vLLM serves it",
    }

    def check(self, technique: Technique, builder: SglangPlanBuilder) -> None:
        config = cast("QuantConfig", technique.config)
        reason = self.unsupported_formats.get(config.format)
        if reason is not None:
            raise UnsupportedBackendError(f"quant format {config.format!r} has no SGLang kernel: {reason}")
        super().check(technique, builder)

    def level(self, technique: Configured) -> Support:
        config = cast("QuantConfig", technique.config)
        if config.format in self.unsupported_formats:
            return Support.UNSUPPORTED
        return super().level(technique)

    def reason_of(self, technique: Configured) -> str:
        """Why SGLang refuses the configured format, or :attr:`reason` (what it runs).

        Parameters
        ----------
        technique : Configured
            The technique, or any object with its ``config``.

        Returns
        -------
        str
            The reason shown by :func:`economize.backend_support`.
        """
        config = cast("QuantConfig", technique.config)
        return self.unsupported_formats.get(config.format, self.reason)


@register_sglang_technique
class LittleBitSglang(DelegatedSglang):
    """``littlebit``: refused (SGLang would serve the binary factors multiplied out)."""

    technique = "littlebit"
    role = Role.WEIGHTS
    support = Support.UNSUPPORTED
    reason = ("SGLang has no format for LittleBit's binary factors and no LittleBit GEMM, so they would be "
              "multiplied out into dense weights and the whole saving lost; run littlebit with the transformers "
              "backend")
    vllm = LittleBitVllm


@register_sglang_technique
class PruneSglang(DelegatedSglang):
    """``prune``: refused, except the explicit masked-dense reference ``semi_structured=False`` (served dense).

    SGLang 0.5.21 refuses the 2:4 compressed-tensors scheme (``CompressedTensorsW4A16Sparse24 is not supported
    now``) and has no other sparse checkpoint format.
    """

    technique = "prune"
    role = Role.WEIGHTS
    support = Support.UNSUPPORTED
    reason = ("SGLang has no sparse checkpoint format and no 2:4 GEMM (it refuses the compressed-tensors 2:4 "
              "scheme), so the pruned model would run at dense cost; pass prune(semi_structured=False) to serve the "
              "masked dense reference (simulated: same outputs, no memory or speed saving)")
    vllm = PruneVllm

    def reason_of(self, technique: Configured) -> str:
        """The refusal, or what the reference serves (the level follows :class:`PruneVllm`)."""
        if self.level(technique) is Support.DENSIFIED:
            return PruneVllm.reference_reason
        return self.reason


@register_sglang_technique
class DepthPruneSglang(DelegatedSglang):
    technique = "depth_prune"
    role = Role.WEIGHTS
    support = Support.NATIVE
    reason = "the shallower model (layers removed, config renumbered) is a plain checkpoint"
    vllm = DepthPruneVllm


@register_sglang_technique
class LowRankSglang(SglangTechnique):
    """``lowrank``: refused (SGLang has no registry for a custom linear method, so the factors would be multiplied
    out)."""

    technique = "lowrank"
    role = Role.WEIGHTS
    support = Support.UNSUPPORTED
    reason = ("SGLang 0.5.21 has no registry for a factored linear method (its quantization methods are a fixed "
              "table of built-in configs), so the factors would be multiplied out into "
              "dense weights and the memory and compute saving lost; serve lowrank with vLLM (economize's "
              "factored linear method) or export it to ONNX Runtime")

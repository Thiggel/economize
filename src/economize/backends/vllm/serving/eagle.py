"""vLLM adapter of ``eagle`` (EAGLE-1/2): the draft layer as vLLM's EAGLE-1 draft model (``method="eagle"``).

A head without ``fc`` bias runs on vLLM's own ``EagleLlamaForCausalLM``; a head with one (the default of
:class:`~economize.techniques.eagle.EagleConfig`) on economize's subclass with a biased ``fc``
(:mod:`economize.backends.vllm.eagle`), registered by economize's vLLM plugin. vLLM 0.30 verifies one chain per
request, so an EAGLE-2 dynamic tree is served as the chain of its draft steps.
"""

from __future__ import annotations

from ....core.technique import Technique
from ...exporters import UnsupportedBackendError
from .base import Configured, PlanBuilder, Support, register_vllm_technique
from .drafters import _Exported

__all__ = ["EagleVllm"]


@register_vllm_technique
class EagleVllm(_Exported):
    """``eagle``: vLLM's EAGLE-1 draft model (the exported folder of
    :class:`~economize.backends.vllm.eagle.EagleVllmExporter`)."""

    technique = "eagle"
    support = Support.NATIVE
    reason = ("method='eagle' (one-layer Llama draft config, fc and layers.0 weights, the target's embedding and LM "
              "head shared); an fc bias through economize's vLLM plugin (EagleEconomizeLlamaForCausalLM)")
    exporter = "eagle"

    def level(self, technique: Configured) -> Support:
        return Support.PLUGIN if bool(getattr(technique.config, "fc_bias", True)) else Support.NATIVE

    def method(self, technique: Technique) -> str | None:
        return "eagle"

    def check(self, technique: Technique, builder: PlanBuilder) -> None:
        if getattr(technique.config, "zero_source_first", False):
            raise UnsupportedBackendError("vLLM's EAGLE reads the target's state at the first draft step; an eagle "
                                          "drafter trained with zero_source_first=True has no vLLM equivalent")

    def contribute(self, technique: Technique, builder: PlanBuilder) -> None:
        super().contribute(technique, builder)
        builder.note(self.technique, "vLLM 0.30 verifies one chain per request, so EAGLE-2's dynamic tree is "
                                     "served as a chain of num_speculative_tokens draft steps")


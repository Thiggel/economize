"""vLLM serving of EAGLE-1/2 heads trained with economize.

Importing this subpackage (which :mod:`economize.backends.vllm` does, through :mod:`pkgutil`) registers the
``"vllm/eagle"`` exporter (:class:`EagleVllmExporter`) and, for heads with an ``fc`` bias, the drafter entry through
which the generic plugin registers :class:`economize.backends.vllm.eagle.model.EagleEconomizeLlamaForCausalLM`
(architecture ``EagleEconomizeLlamaForCausalLM``) with vLLM. A head without ``fc`` bias runs on vLLM's own
``EagleLlamaForCausalLM``. Both are drafted by vLLM's EAGLE proposer (``method="eagle"``). The model module is not
imported here, so importing this subpackage does not import vLLM.
"""

from __future__ import annotations

from ..drafters import VllmDrafter, register_vllm_drafter
from .export import BIASED_ARCHITECTURE, CONFIG_KEY, EagleVllmExporter

__all__ = ["EAGLE_DRAFTER", "EagleVllmExporter"]

#: The biased EAGLE drafter's entry in :data:`~economize.backends.vllm.drafters.VLLM_DRAFTERS`.
EAGLE_DRAFTER = register_vllm_drafter(VllmDrafter(
    technique="eagle",
    config_key=CONFIG_KEY,
    architecture=BIASED_ARCHITECTURE,
    model_class=f"{__name__}.model:EagleEconomizeLlamaForCausalLM",
    speculators_algorithm=None,
    method="eagle",
))

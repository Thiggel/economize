"""The draft model class vLLM instantiates for an exported EAGLE-1/2 drafter with an ``fc`` bias (architecture
``EagleEconomizeLlamaForCausalLM``).

vLLM 0.30's ``EagleLlamaForCausalLM`` is EAGLE-1 with a bias-free ``fc``. This subclass replaces ``fc`` by the same
replicated linear map with a bias and leaves everything else to vLLM (weight loading, the shared embedding and LM
head, the EAGLE proposer). Importing this module imports vLLM; vLLM imports it lazily, through the
:class:`~economize.backends.vllm.drafters.VllmDrafter` of :mod:`economize.backends.vllm.eagle`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.llama_eagle import EagleLlamaForCausalLM
from vllm.model_executor.models.utils import maybe_prefix

if TYPE_CHECKING:
    from vllm.config import VllmConfig

__all__ = ["EagleEconomizeLlamaForCausalLM"]


class EagleEconomizeLlamaForCausalLM(EagleLlamaForCausalLM):
    """vLLM's EAGLE-1 draft model with a bias on ``fc`` (``fc.bias`` in the exported weights)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        inner = self.model
        old = inner.fc
        inner.fc = ReplicatedLinear(
            input_size=old.input_size,
            output_size=old.output_size,
            bias=True,
            params_dtype=old.weight.dtype,
            quant_config=inner.quant_config,
            prefix=maybe_prefix(maybe_prefix(prefix, "model"), "fc"),
            return_bias=False,
        )

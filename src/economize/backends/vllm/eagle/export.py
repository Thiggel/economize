"""The ``"vllm/eagle"`` exporter: an economize EAGLE-1/2 drafter as the draft model folder vLLM's EAGLE loads.

The folder is the layout of the published EAGLE-1 heads (``yuhuili/EAGLE-LLaMA3-Instruct-8B``), the inverse of
:func:`economize.techniques.eagle.formats.state_from_eagle`: a one-layer Llama ``config.json`` and the tensors
``fc.*`` and ``layers.0.*`` (no input norm, no final norm, no LM head). The embedding and the LM head are left out,
so vLLM shares the target's (``process_eagle_weight``). The draft layer's rotary table is the technique's own
(``rope_theta`` set) or the target's table the technique uses, as for EAGLE-3.

vLLM 0.30's EAGLE-1 model (``EagleLlamaForCausalLM``, which ``EAGLEConfig`` builds for ``architectures=
["LlamaForCausalLM"]`` and ``method="eagle"``) computes what :class:`~economize.techniques.eagle.EagleTechnique`
does: ``fc([E[x]; f])`` with ``f`` the target's last hidden state after its final norm (or the draft layer's own
output at later draft steps), one decoder layer without input norm, and the target's LM head on ``hidden +
residual`` without a final norm. Its ``fc`` has no bias, so

* an ``EagleConfig(fc_bias=False)`` drafter exports as the plain Llama config, served by vLLM's own model;
* a drafter with an ``fc`` bias (the default, as in the EAGLE reference code) exports with the architecture
  :data:`BIASED_ARCHITECTURE` and the config block ``economize_eagle``, which economize's vLLM plugin maps to
  :class:`economize.backends.vllm.eagle.model.EagleEconomizeLlamaForCausalLM` (vLLM's model with a biased ``fc``).

Pass the folder as the ``model`` of ``speculative_config`` with ``method="eagle"``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from ...exporters import DrafterExporter, register_exporter
from ..eagle3.export import _rope_parameters

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ....techniques.eagle.technique import EagleTechnique  # noqa: F401  (named in a string subscript)
    from ...exporters import ExportOptions

__all__ = ["BIASED_ARCHITECTURE", "CONFIG_KEY", "LAYER_ARCHITECTURE", "EagleVllmExporter"]

#: Architecture of a drafter without ``fc`` bias (vLLM's ``EAGLEConfig`` makes it ``EagleLlamaForCausalLM``).
LAYER_ARCHITECTURE = "LlamaForCausalLM"
#: Architecture of a drafter with an ``fc`` bias (``EAGLEConfig`` keeps names that start with ``Eagle``).
BIASED_ARCHITECTURE = "EagleEconomizeLlamaForCausalLM"
#: The config block of a drafter with an ``fc`` bias.
CONFIG_KEY = "economize_eagle"


@register_exporter("vllm", "eagle")
class EagleVllmExporter(DrafterExporter["EagleTechnique"]):
    """An EAGLE-1/2 drafter as vLLM's EAGLE draft model, see the module docstring."""

    def config(self, model: nn.Module, **options: Unpack[ExportOptions]) -> dict[str, object]:
        """The ``config.json`` of the exported drafter (``options`` are accepted and ignored)."""
        return self.build_config(model)

    def build_config(self, model: nn.Module) -> dict[str, object]:
        """The ``config.json`` of the exported drafter.

        Args:
            model: An EfficientModel with an ``eagle`` technique (or the technique).
        """
        technique = self.technique_of(model)
        adapter = technique.adapter
        text = adapter.config
        layer = technique.layer
        biased = layer.fc.bias is not None
        config: dict[str, object] = {
            "architectures": [BIASED_ARCHITECTURE if biased else LAYER_ARCHITECTURE],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": int(adapter.hidden_size),
            "intermediate_size": int(layer.mlp.gate_proj.out_features),
            "num_attention_heads": int(layer.num_heads),
            "num_key_value_heads": int(layer.num_kv_heads),
            "head_dim": int(layer.head_dim),
            "hidden_act": "silu",
            # vLLM's Llama layer reads "bias" as attention_bias too, so the fc bias is never written under that name
            "attention_bias": layer.self_attn.q_proj.bias is not None,
            "mlp_bias": False,
            "rms_norm_eps": float(layer.post_attention_layernorm.eps),
            "vocab_size": int(adapter.vocab_size),
            "max_position_embeddings": int(getattr(text, "max_position_embeddings", None) or 4096),
            "rope_parameters": _rope_parameters(technique),
            "tie_word_embeddings": False,
            "torch_dtype": str(technique.dtype).removeprefix("torch."),
        }
        if biased:
            config[CONFIG_KEY] = {"fc_bias": True}
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = getattr(text, key, None)
            if value is not None:
                config[key] = value
        return config

    def live_tensors(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """The drafter's tensors under their official names, as they live in the model (detached)."""
        technique = self.technique_of(model)
        out: dict[str, torch.Tensor] = {}
        for name, tensor in technique.state_dict().items():
            if name.startswith("rotary."):
                continue  # a cos/sin cache, rebuilt by vLLM from rope_parameters
            leaf = name.removeprefix("layer.")
            out[leaf if leaf.startswith("fc.") else "layers.0." + leaf] = tensor.detach()
        bias = out.get("layers.0.self_attn.q_proj.bias")
        if bias is not None and "layers.0.self_attn.o_proj.bias" not in out:
            # vLLM ties o_proj's bias to attention_bias (llama.py bias_o_proj); the drafter has none, so it is zero
            weight = out["layers.0.self_attn.o_proj.weight"]
            out["layers.0.self_attn.o_proj.bias"] = bias.new_zeros(weight.shape[0])
        return out

    def tensors(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """:meth:`live_tensors` on the CPU, contiguous, in their own dtype."""
        return {name: tensor.to("cpu").contiguous() for name, tensor in self.live_tensors(model).items()}

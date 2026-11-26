"""KIVI KV cache read as packed codes by the attention kernel (``kivi_fused``).

``kivi_fused`` stores the cache exactly as ``kivi`` does (:class:`~economize.techniques.kv_quant.PackedKIVICache`:
packed codes with fp16 scales and zero points, and the recent entries in a short full-precision ring, no dense
buffer) and requires an attention kernel that reads the ``"kivi"`` packed format
(:mod:`economize.attention.kivi`, part of ``"economize"``). Decoding passes then attend over the codes directly, so
attention reads ``bits / 8`` bytes per quantized element plus the group scales, and the cache holds only those
bytes::

    import economize
    import economize.attention
    from economize.techniques.kv_kivi_fused import FusedKIVIConfig

    economize.attention.install()
    hf_model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="economize")
    model = economize.apply(hf_model, FusedKIVIConfig(bits=2, group_size=32, residual_length=128))

The kernel dequantizes with the arithmetic of ``kivi``, so greedy outputs equal those of ``kivi`` under the same
attention implementation. Passes longer than ``headroom`` (the prompt) attend over a transient dense copy of the
layer that is freed after the layer has run. Decoding runs eagerly (no CUDA graphs).
"""

from __future__ import annotations

from .fused import FusedKIVIConfig, FusedKIVITechnique

__all__ = ["FusedKIVIConfig", "FusedKIVITechnique"]

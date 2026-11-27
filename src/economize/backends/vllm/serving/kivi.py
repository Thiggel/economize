"""``kivi`` and ``kivi_fused``: KIVI's quantized KV cache on vLLM, through economize's ``CUSTOM`` attention backend.

=================================  ==============================================================================
economize                          vLLM 0.30 with economize's plugin
=================================  ==============================================================================
``kivi`` / ``kivi_fused``          attention backend ``CUSTOM`` (:mod:`economize.backends.vllm.kivi`): vLLM's paged
                                   KV cache holds only the packed 2/4/8-bit codes of every token, its value scales
                                   and zero points and its share of its key group's scales and zero points (keys per
                                   channel over groups of tokens, values per token over groups of channels); the
                                   ``residual_length`` most recent tokens stay in full precision in a small
                                   per-request ring outside the pages, and attention dequantizes the codes in
                                   registers. Both techniques run this one packed path.
``bits`` / ``group_size`` /        ``additional_config["economize_kivi"]``; the page size is ``lcm(16,
``residual_length``                group_size)`` tokens, so a key group never spans two pages
``layers=(...)``                   refused unless it lists every layer: the backend gives every attention layer the
                                   compact cell, and vLLM's KV cache has one page size per attention group
=================================  ==============================================================================

vLLM sizes its KV cache from the compact cell (:class:`economize.backends.vllm.kivi.layout.CellLayout`), so the same
memory holds several times as many tokens as a 16-bit cache (``num_gpu_blocks``). The ring takes
``max_num_seqs * kv_heads * (residual_length + 2 (1 + k)) * 2 * head_size`` elements per layer (``k`` speculative
tokens), allocated before vLLM profiles its memory.

Refused, with the reason in the error: a subset of layers, sliding-window or other non-full attention layers, head
sizes that are not a power of two of at least 16, drafters with attention layers or proposers of their own
(EAGLE-3, Medusa, draft models, n-gram lookup, ...), StreamingLLM's eviction and DFlash.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from ....core.technique import Technique
from ....errors import ConfigError
from ...exporters import UnsupportedBackendError
from ..kivi.layout import CONFIG_KEY, KIVIEntry, KIVISettings
from .base import PlanBuilder, Role, Support, VllmTechnique, adapter_for, register_vllm_technique

if TYPE_CHECKING:
    from ....techniques.kv_quant.kivi import KIVIConfig

__all__ = ["CONFIG_KEY", "KIVI_ATTENTION", "SELF_DRAFTERS", "FusedKIVIVllm", "KIVIVllm", "kivi_entry"]

#: vLLM's name of the attention backend economize registers for KIVI.
KIVI_ATTENTION = "CUSTOM"
#: Smallest head size of the backend's kernels.
_MIN_HEAD = 16
#: Drafters that draft with the target's own attention layers: their passes run the KIVI backend with the target's
#: request index and write only the full-precision ring.
SELF_DRAFTERS = frozenset({"jump", "early_exit", "free", "layer_skip"})
#: Techniques that cannot share an engine with KIVI's backend, with the reason.
_REFUSED = {
    "kv_evict": "StreamingLLM runs its own CUSTOM attention backend, and vLLM runs one attention backend per engine",
    "dflash": "DFlash's drafter attends bidirectionally over its block, which KIVI's causal kernels do not compute",
}


def kivi_entry(technique: Technique, num_layers: int) -> KIVIEntry:
    """The ``additional_config`` entry of a ``kivi`` / ``kivi_fused`` technique on a target of ``num_layers``
    (``layers`` is empty when the technique covers every layer)."""
    config = cast("KIVIConfig", technique.config)
    layers = sorted(int(layer) for layer in config.layers)
    if layers == list(range(1, num_layers + 1)):
        layers = []
    return {"bits": int(config.bits), "group_size": int(config.group_size),
            "residual_length": int(config.residual_length), "layers": layers, "num_layers": int(num_layers),
            "fused": config.technique == "kivi_fused"}


def _settings(entry: KIVIEntry) -> KIVISettings:
    return KIVISettings(entry["bits"], entry["group_size"], entry["residual_length"])


@register_vllm_technique
class KIVIVllm(VllmTechnique):
    """``kivi``: KIVI's packed KV cache in vLLM's pages, attended by economize's paged KIVI kernel."""

    technique = "kivi"
    role = Role.KV_CACHE
    support = Support.PLUGIN
    reason = ("economize's CUSTOM attention backend: vLLM's pages hold only KIVI's packed codes, scales and zero "
              "points (per-channel keys, per-token values), the full-precision residual lives in a per-request "
              "ring, and attention dequantizes the codes in registers")

    def check(self, technique: Technique, builder: PlanBuilder) -> None:
        for name, why in _REFUSED.items():
            if name in builder.techniques:
                raise UnsupportedBackendError(f"{self.technique} and {name} are not served together on vLLM: {why}")
        for name in builder.techniques:
            if name in SELF_DRAFTERS or name in _REFUSED or adapter_for(name).role is not Role.DRAFTER:
                continue
            raise UnsupportedBackendError(
                f"{self.technique} and the {name!r} drafter are not served together on vLLM: KIVI's backend keeps "
                "each request's full-precision residual in a ring indexed by the target's request index, and a "
                "drafter with attention layers or a proposer of its own would run them on the KIVI backend with "
                f"draft metadata that has not been verified against it (served drafters: {sorted(SELF_DRAFTERS)})")
        adapter = builder.model.adapter
        num_layers = int(adapter.num_layers)
        entry = kivi_entry(technique, num_layers)
        try:
            settings = _settings(entry)
        except ConfigError as error:
            raise UnsupportedBackendError(f"{self.technique} on vLLM: {error}") from error
        if entry["layers"]:
            raise UnsupportedBackendError(
                f"{self.technique} on vLLM quantizes every layer: its backend gives every attention layer KIVI's "
                "compact cell, and a dense layer would need pages of another size in the same KV cache; drop "
                "layers=(...)")
        for index in range(1, num_layers + 1):
            spec = adapter.attention_spec(index)
            if spec.kind != "full":
                raise UnsupportedBackendError(
                    f"layer {index} is a {spec.kind!r} layer; KIVI on vLLM serves full-attention models only "
                    "(vLLM frees the pages a sliding window has left, and the backend has no windowed kernel)")
            head = int(adapter.head_geometry(index).head_dim)
            if head < _MIN_HEAD or head & (head - 1):
                raise UnsupportedBackendError(
                    f"layer {index} has head size {head}; KIVI on vLLM needs a power of two of at least {_MIN_HEAD} "
                    "(the packed cell and the attention kernel's channel tiles)")
            if head % settings.per_byte:
                raise UnsupportedBackendError(f"layer {index}: head size {head} is not a multiple of the "
                                              f"{settings.per_byte} codes a byte holds")

    def contribute(self, technique: Technique, builder: PlanBuilder) -> None:
        entry = kivi_entry(technique, int(builder.model.adapter.num_layers))
        builder.set_additional(CONFIG_KEY, entry, owner=self.technique)
        builder.require_attention(KIVI_ATTENTION, owner=self.technique)
        builder.require_v2_runner(self.technique, "the KIVI ring is indexed by the V2 model runner's request index")
        builder.set_engine("enable_prefix_caching", False, owner=self.technique)
        builder.set_engine("enable_chunked_prefill", False, owner=self.technique)
        builder.set_engine("block_size", _settings(entry).block_multiple, owner=self.technique)
        builder.note(self.technique, f"vLLM's pages hold only KIVI's {entry['bits']}-bit codes with their scales and "
                                     f"zero points (group_size {entry['group_size']}); keys are quantized in blocks "
                                     f"of residual_length ({entry['residual_length']}) once a block is complete, "
                                     "values once they are residual_length tokens old, as in economize's HF "
                                     "KIVICache; prefix caching and chunked prefill are off")
        builder.note(self.technique, "the most recent tokens live in full precision in a per-request ring of "
                                     "residual_length + 2 (1 + k) slots per layer and KV head, sized by "
                                     "max_num_seqs and allocated before vLLM sizes its KV cache")
        if any(name in SELF_DRAFTERS for name in builder.techniques):
            builder.note(self.technique, "draft passes write only the ring; a verification pass quantizes up to the "
                                         "frontiers of the tokens committed before it, so speculative decoding "
                                         "moves the frontiers per pass instead of per token, and its tokens can "
                                         "differ from plain KIVI decoding where the two round differently")
        builder.note(self.technique, "a request that vLLM preempts and recomputes is quantized again from its "
                                     "recomputed K/V; kivi and kivi_fused run the same packed backend")


@register_vllm_technique
class FusedKIVIVllm(KIVIVllm):
    """``kivi_fused``: the same packed cache and kernel as ``kivi`` (both are economize's packed KIVI path)."""

    technique = "kivi_fused"
    reason = ("economize's CUSTOM attention backend: vLLM's pages hold only KIVI's packed codes, scales and zero "
              "points, and the paged KIVI kernel dequantizes them in registers on every pass (the same path as "
              "kivi)")

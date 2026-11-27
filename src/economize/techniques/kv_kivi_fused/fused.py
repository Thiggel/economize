"""``kivi_fused``: :mod:`economize.techniques.kv_quant.kivi` attended over as packed codes by the attention kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from ...attention.registry import ATTENTION_KERNELS, accepts_packed_kv
from ...core.metadata import Family, Saving, TechniqueInfo
from ...core.technique import register_technique
from ...errors import ConfigError, IncompatibleTechniquesError
from ...runtime import KVCache
from .._kv import CacheWrapper, layer_indices
from ..kv_quant.kivi import KIVIConfig, KIVITechnique
from ..kv_quant.packed import PackedKIVICache

if TYPE_CHECKING:
    from ...arch import ArchAdapter

__all__ = ["FusedKIVIConfig", "FusedKIVITechnique"]

FORMAT = "kivi"


@dataclass(frozen=True)
class FusedKIVIConfig(KIVIConfig):
    """KIVI KV-cache quantization whose packed codes the attention kernel reads.

    Attributes:
        bits: Bits per quantized element (2, 4 or 8).
        group_size: Tokens per key group (per channel) and channels per value group (per token).
        residual_length: Most recent tokens kept in full precision (a multiple of ``group_size``).
        layers: 1-indexed layers whose cache is quantized (empty: every layer).
        headroom: Ring slots beyond ``residual_length`` for the uncommitted tokens of one cycle.
    """

    technique: ClassVar[str] = "kivi_fused"

    def validate(self, adapter: ArchAdapter) -> None:
        super().validate(adapter)
        if self.kivi_storage != "packed":
            raise ConfigError(f"kivi_fused stores its layers packed; storage={self.storage!r} is not supported")
        implementation = str(getattr(adapter.config, "_attn_implementation", None) or "eager")
        if not accepts_packed_kv(implementation, FORMAT):
            fused = [name for name in ATTENTION_KERNELS.names() if accepts_packed_kv(name, FORMAT)]
            raise IncompatibleTechniquesError(
                f"kivi_fused needs an attention kernel that reads KIVI codes, the model runs {implementation!r}; "
                f"load it with attn_implementation in {fused} (after economize.attention.install()) or use kivi"
            )


@register_technique
class FusedKIVITechnique(KIVITechnique):
    """KIVI quantization of the KV cache, attended over as packed codes (see :class:`FusedKIVIConfig`).

    The cache is :class:`~economize.techniques.kv_quant.PackedKIVICache` with packed reads required: decoding
    passes hand the kernel the codes, scales, zero points and the full-precision ring, and no dense buffer exists.
    """

    name: ClassVar[str] = FusedKIVIConfig.technique
    packed_format: ClassVar[str | None] = FORMAT
    config_class: ClassVar[type[FusedKIVIConfig]] = FusedKIVIConfig
    info = TechniqueInfo(family=Family.KV_QUANTIZATION, saves=Saving.KV_MEMORY | Saving.LATENCY, lossless=False)
    config: FusedKIVIConfig

    def make_wrapper(self, cache: KVCache) -> CacheWrapper:
        if isinstance(cache, CacheWrapper):  # attach() refuses every recipe that gets here
            raise ConfigError(f"{self.name}: another wrapper ({type(cache).__name__}) owns the cache buffers")
        return PackedKIVICache(cache, self.config, layer_indices(self.config.layers, self.adapter), reads_packed=True)

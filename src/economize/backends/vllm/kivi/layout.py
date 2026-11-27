"""KIVI's compact paged cell layout for vLLM (no vLLM, no triton).

vLLM stores one *cell* per (page, KV head, token) of every attention layer: ``2 * head_size`` elements of the cache
dtype for dense K/V, or ``state_content_bytes`` bytes when a backend declares them. KIVI's cell holds only the packed
form of a token, so a page holds the same tokens in far fewer bytes and vLLM's block manager fits more of them::

    [ key codes: D/pb bytes | value codes: D/pb bytes | value scales: nvg | value zeros: nvg | key aux: ka ]
    (scales, zero points and key aux are ``aux_size``-byte floats; the cell is padded to 16 bytes)

* Codes are packed along the channel axis like :func:`economize.attention.kivi.pack_codes` (``pb = 8 // bits``
  codes per byte).
* Values are quantized per token over groups of ``vg`` channels, so a token's cell holds its own ``nvg = D / vg``
  scales and zero points.
* Keys are quantized per channel over groups of ``g`` tokens, so a group of ``g`` tokens shares ``2 * D`` floats
  (``D`` scales, then ``D`` zero points). They are spread over the group's cells, ``ka = ceil(2D / g)`` per cell:
  entry ``e`` of the group that starts at token ``s0`` lives in the cell of token ``s0 + e // ka`` at aux slot
  ``e % ka``. vLLM's page size is a multiple of ``g``, so a group never spans two pages.
* Scales and zero points are fp16 (2 bytes, the format of KIVI's kernels) in an fp16 cache, where every one of them
  fits fp16, and fp32 (4 bytes) otherwise, so a bf16 or fp32 cache keeps a scale beyond the fp16 range exactly
  (economize's HF runtime keeps such a scale in fp32 too).

The most recent tokens, which KIVI keeps in full precision, do not live in the pages: the attention backend keeps
them in a small per-request ring (:mod:`economize.backends.vllm.kivi.backend`). A cell is written once, when its
token leaves that residual.

:class:`KIVISettings` is the engine's configuration (``additional_config["economize_kivi"]``), written by
:class:`economize.backends.vllm.serving.kivi.KIVIVllm`. The torch definition the kernels are tested against lives
in :mod:`economize.backends.vllm.kivi._reference`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict

import torch

from ....errors import ConfigError
from ..engine_settings import EngineConfig, EngineSettings

__all__ = ["CONFIG_KEY", "SETTINGS", "CellLayout", "KIVIEntry", "KIVISettings", "aux_size_of", "cell_layout",
           "settings_of"]

#: The ``additional_config`` key of an engine that serves KIVI.
CONFIG_KEY = "economize_kivi"
#: vLLM's Triton kernels need pages of a multiple of 16 tokens.
_TRITON_BLOCK = 16


class _KIVIRequired(TypedDict):
    bits: int
    group_size: int
    residual_length: int


class KIVIEntry(_KIVIRequired, total=False):
    """The ``additional_config`` entry of an engine that serves KIVI (the fields of :class:`KIVISettings`, with
    ``layers`` as a list)."""

    layers: list[int]
    num_layers: int
    fused: bool


@dataclass(frozen=True)
class KIVISettings:
    """KIVI's configuration of one engine.

    Attributes:
        bits: Bits per quantized element (2, 4 or 8).
        group_size: Tokens per key group and channels per value group (``g``).
        residual_length: Most recent tokens kept in full precision (``R``, a multiple of ``g``).
        layers: 1-indexed decoder layers that quantize; empty means all (the backend serves only all).
        num_layers: Decoder layers of the target model.
        fused: Whether the technique is ``kivi_fused`` (the backend runs the same packed path for both).
        speculative_tokens: Draft tokens per verification pass of the engine (0 without speculative decoding).
        max_num_seqs: Requests the engine runs at once (rows of the per-request ring and frontier state).
    """

    bits: int
    group_size: int
    residual_length: int
    layers: frozenset[int] = frozenset()
    num_layers: int = 0
    fused: bool = False
    speculative_tokens: int = 0
    max_num_seqs: int = 0

    def __post_init__(self) -> None:
        if self.bits not in (2, 4, 8):
            raise ConfigError(f"KIVI quantizes to 2, 4 or 8 bits, not {self.bits}")
        g = self.group_size
        if g < 1 or g & (g - 1):
            raise ConfigError(f"economize's vLLM KIVI backend needs a power-of-two group_size, not {g}")
        if self.residual_length < g or self.residual_length % g:
            raise ConfigError(f"residual_length ({self.residual_length}) must be a positive multiple of group_size "
                              f"({g})")

    @property
    def per_byte(self) -> int:
        """Codes per byte."""
        return 8 // self.bits

    @property
    def block_multiple(self) -> int:
        """vLLM page sizes must be a multiple of this (Triton's 16 tokens and whole key groups)."""
        return math.lcm(_TRITON_BLOCK, self.group_size)

    @property
    def ring(self) -> int:
        """Tokens of the full-precision ring of a request (``C``).

        A pass reads the ring at positions from the key frontier ``(c // R) * R > c - R`` up to ``c`` and writes it
        at ``c`` and beyond: at most ``1 + k`` positions of a verification pass and at most ``k`` more of the
        drafter's passes before the next one (``k`` speculative tokens). ``C = R + 2 (1 + k)`` slots therefore never
        let a write land on a slot whose position is still read.
        """
        return self.residual_length + 2 * (1 + self.speculative_tokens)

    def as_config(self) -> KIVIEntry:
        """The ``additional_config`` entry (JSON-serializable)."""
        return {"bits": self.bits, "group_size": self.group_size, "residual_length": self.residual_length,
                "layers": sorted(self.layers), "num_layers": self.num_layers, "fused": self.fused}


def _engine_int(vllm_config: EngineConfig, section: str, name: str) -> int:
    """An integer field of a ``VllmConfig`` section, 0 when absent (or for a plain ``additional_config`` mapping)."""
    value = getattr(getattr(vllm_config, section, None), name, None)
    return int(value) if isinstance(value, int) else 0


def _parse(entry: KIVIEntry, vllm_config: EngineConfig) -> KIVISettings:
    return KIVISettings(bits=int(entry["bits"]), group_size=int(entry["group_size"]),
                        residual_length=int(entry["residual_length"]),
                        layers=frozenset(int(layer) for layer in entry.get("layers") or ()),
                        num_layers=int(entry.get("num_layers") or 0), fused=bool(entry.get("fused")),
                        speculative_tokens=_engine_int(vllm_config, "speculative_config", "num_speculative_tokens"),
                        max_num_seqs=_engine_int(vllm_config, "scheduler_config", "max_num_seqs"))


#: The KIVI settings of the engine (see :class:`~economize.backends.vllm.engine_settings.EngineSettings`).
SETTINGS: EngineSettings[KIVIEntry, KIVISettings] = EngineSettings(CONFIG_KEY, _parse)
#: The KIVI settings ``vllm_config`` (or a plain ``additional_config`` mapping) asks for, or ``None``.
settings_of = SETTINGS.of


@dataclass(frozen=True)
class CellLayout:
    """Byte offsets inside one cell (see the module docstring).

    Attributes:
        head_size: ``D`` (keys and values).
        element_size: Bytes per element of the model's (and vLLM's dense cache's) dtype.
        aux_size: Bytes per scale and zero point (2 = fp16, 4 = fp32).
        bits: Bits per code.
        group_size: ``g``.
        value_group: Channels per value scale (``g`` when it divides ``D``, else ``D``).
        key_aux: Key scale and zero-point slots per cell (``ka``).
    """

    head_size: int
    element_size: int
    aux_size: int
    bits: int
    group_size: int
    value_group: int
    key_aux: int

    @property
    def value_groups(self) -> int:
        return self.head_size // self.value_group

    @property
    def code_bytes(self) -> int:
        return self.head_size // (8 // self.bits)

    @property
    def off_kc(self) -> int:
        return 0

    @property
    def off_vc(self) -> int:
        return self.code_bytes

    @property
    def off_vs(self) -> int:
        return 2 * self.code_bytes

    @property
    def off_vz(self) -> int:
        return self.off_vs + self.aux_size * self.value_groups

    @property
    def off_ka(self) -> int:
        return self.off_vz + self.aux_size * self.value_groups

    @property
    def end(self) -> int:
        """Bytes in use (before the padding)."""
        return self.off_ka + self.aux_size * self.key_aux

    @property
    def size(self) -> int:
        """Bytes per cell (16-byte aligned, hence a whole number of elements of any cache dtype)."""
        return -(-self.end // 16) * 16

    @property
    def dense_size(self) -> int:
        """Bytes of the same cell in vLLM's dense cache (``2 * head_size`` elements)."""
        return 2 * self.head_size * self.element_size


def aux_size_of(dtype: torch.dtype) -> int:
    """Bytes per scale and zero point in a cache of ``dtype``: fp16 where every scale fits it, else fp32."""
    return 2 if dtype == torch.float16 else 4


def cell_layout(head_size: int, dtype: torch.dtype, settings: KIVISettings) -> CellLayout:
    """The cell of a layer with ``head_size`` channels whose model runs in ``dtype``, under ``settings``.

    Raises:
        ConfigError: The head size does not fit KIVI's packing.
    """
    g, pb = settings.group_size, settings.per_byte
    if head_size < 16 or head_size & (head_size - 1):
        raise ConfigError(f"economize's vLLM KIVI backend needs a power-of-two head size of at least 16, not "
                          f"{head_size}")
    if head_size % pb:
        raise ConfigError(f"{head_size} channels do not pack into whole bytes at {settings.bits} bits")
    value_group = g if head_size % g == 0 else head_size
    key_aux = -(-2 * head_size // g)
    element = torch.empty((), dtype=dtype).element_size()
    return CellLayout(head_size, element, aux_size_of(dtype), settings.bits, g, value_group, key_aux)

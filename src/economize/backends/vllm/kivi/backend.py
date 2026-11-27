"""KIVI as a vLLM attention backend: attention over a paged cache that holds only KIVI's packed tokens.

:meth:`EconomizeKIVIBackend.customize_spec` sets the cell of every attention layer to :class:`~.layout.CellLayout`
(``state_content_bytes``): the 2/4/8-bit codes of a token's key and value, its value scales and zero points, and its
share of its key group's scales and zero points. vLLM's block manager sizes the cache from that cell, so a page of
the same token count takes a fraction of the bytes of a 16-bit page and the same memory holds several times as many
pages (``num_gpu_blocks``). The pages keep no 16-bit copy of a token.

The ``R`` most recent tokens, which KIVI keeps in full precision, live outside the pages in a ring of
:attr:`~.layout.KIVISettings.ring` slots per request and KV head (``[max_num_seqs, kv_heads, C, 2, D]`` in the
model's dtype), with the quantization frontiers in a small int32 state (``[max_num_seqs, kv_heads, 2]``). Both are
allocated per layer when the model's weights are loaded, before vLLM profiles its memory, so the cache is sized
around them. A request's row is vLLM's persistent request index (``CommonAttentionMetadata.req_idx`` of the V2 model
runner), which the metadata builder copies into a persistent device buffer that CUDA graphs replay.

Every forward of a layer (vLLM's own cache write is skipped, ``forward_includes_kv_cache_update``):

1. :func:`~.kernels.update_cache`: on a target pass, quantize into the pages what crosses KIVI's frontiers (keys below
   ``(c // R) * R``, values below ``c - R``, ``c`` = tokens before the pass, as in economize's HF ``KIVICache``; a
   prompt pass quantizes its own keys and values up to the frontiers of the whole prompt), then write the pass's
   keys and values into the ring. A drafter's pass (builders marked by
   :func:`economize.backends.vllm.custom_attention.mark_draft_builders`) only writes the ring, at positions the
   next verification pass rewrites.
2. :func:`~.kernels.kivi_attention`: causal attention that dequantizes the codes of quantized tokens in registers,
   reads the ring for the full-precision ones and the pass's own tensors for its new tokens.

``kivi`` and ``kivi_fused`` run this same path (both are real packed storage; ``kivi_fused`` names the HF technique
whose packed kernel this is).

What is refused (:class:`economize.backends.vllm.serving.kivi.KIVIVllm` refuses it before an engine starts, the
backend again at startup): prefix caching and chunked prefill (a page is quantized for one request's frontiers, and
a prompt is quantized in one pass), sliding windows, ALiBi, KV sharing, cross / encoder attention, MLA, quantized
outputs, multimodal prefix attention, context parallelism and data parallelism. A preempted request is recomputed
from its prompt and quantized again, as a new request would be.

Importing this module imports vLLM.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)

from ....errors import ConfigError
from ..custom_attention import is_draft_builder
from .layout import SETTINGS, CellLayout, KIVISettings, cell_layout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import CommonAttentionMetadata, MultipleOf
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec

__all__ = ["EconomizeKIVIBackend", "EconomizeKIVIImpl", "EconomizeKIVIMetadataBuilder"]

logger = logging.getLogger(__name__)

#: Queries per request above which the attention launches only the row tiles each request has (prompt batches).
_TILE_MAP_QUERIES = 64
#: The ring row of every request row of the current pass, per device (``-1``: padding). Target builders write it,
#: the drafter's builders of the same batch read it (vLLM's speculators pass no request index).
_REQ_IDX: dict[torch.device, torch.Tensor] = {}


def _settings() -> KIVISettings:
    settings = SETTINGS.current()
    if settings is None:
        raise ConfigError("economize's vLLM KIVI backend runs without its additional_config entry "
                          "(serve it through economize.backends.vllm.serving.to_vllm)")
    return settings


class EconomizeKIVIMetadataBuilder(TritonAttentionMetadataBuilder):
    """Triton's metadata plus what KIVI's kernels read: whether the pass quantizes, the request index and the key
    extent of the launch."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # draft steps rebuild their metadata, so every step reads the current request index
    supports_draft_decode_metadata_update = False

    def __init__(self, kv_cache_spec: AttentionSpec, layer_names: list[str], vllm_config: VllmConfig,
                 device: torch.device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.kivi = SETTINGS.bind(vllm_config) or _settings()
        parallel = vllm_config.parallel_config
        for name in ("data_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size"):
            if int(getattr(parallel, name, 1) or 1) > 1:
                raise ConfigError(f"economize's vLLM KIVI backend serves {name} = 1 only (its per-request ring is "
                                  f"indexed by one runner's request table)")
        rows = int(vllm_config.scheduler_config.max_num_seqs)
        buffer = _REQ_IDX.get(device)
        if buffer is None or buffer.shape[0] != rows:
            buffer = _REQ_IDX[device] = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.kivi_req_idx = buffer

    def build(self, common_prefix_len: int, common_attn_metadata: CommonAttentionMetadata,
              fast_build: bool = False) -> TritonAttentionMetadata:
        if common_prefix_len > 0:
            raise ConfigError("economize's vLLM KIVI backend has no cascade attention (prefix caching is off)")
        cam = common_attn_metadata
        metadata = super().build(common_prefix_len, cam, fast_build)
        quantize = not is_draft_builder(self)
        if quantize:
            if cam.req_idx is None:
                raise ConfigError("economize's vLLM KIVI backend needs vLLM's per-request index "
                                  "(CommonAttentionMetadata.req_idx, set by the V2 model runner)")
            rows = self.kivi_req_idx.shape[0]
            host = np.full(rows, -1, dtype=np.int32)
            index = np.asarray(cam.req_idx[:cam.num_reqs], dtype=np.int64)
            if index.size and (index.min() < 0 or index.max() >= rows):
                raise ConfigError(f"vLLM request index {int(index.max())} outside KIVI's {rows} ring rows")
            host[:index.size] = index
            # stream-ordered behind the previous pass's kernels, without a host synchronization
            source = torch.from_numpy(host)
            if self.kivi_req_idx.is_cuda:
                source = source.pin_memory()
            self.kivi_req_idx.copy_(source, non_blocking=True)
        metadata.kivi_quantize = quantize
        metadata.kivi_req_idx = self.kivi_req_idx
        # vLLM plans graph capture (and a drafter's steps) with max_model_len, eager passes with the batch's longest
        metadata.kivi_keys = int(cam.max_seq_len)
        metadata.kivi_query_lens = (np.diff(cam.query_start_loc_cpu.numpy()) if cam.max_query_len > _TILE_MAP_QUERIES
                                    else None)
        metadata.kivi_tiles = {}
        return metadata


class EconomizeKIVIImpl(TritonAttentionImpl):
    """KIVI's cache update and attention over the compact pages and the per-request ring."""

    # Any: forwarded unchanged to the vLLM base-class constructor, whose signature varies across vLLM versions.
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kivi = _settings()
        if self.kivi.layers:
            raise ConfigError("economize's vLLM KIVI backend quantizes every layer (one compact page size for the "
                              f"whole KV cache), not layers {sorted(self.kivi.layers)}")
        if self.alibi_slopes is not None:
            raise ConfigError("economize's vLLM KIVI backend has no ALiBi")
        if tuple(self.sliding_window) != (-1, -1):
            raise ConfigError("economize's vLLM KIVI backend has no sliding-window attention")
        if getattr(self, "chunk_lookback", None) not in (None, -1):
            raise ConfigError("economize's vLLM KIVI backend has no chunked-lookback attention")
        if getattr(self, "kv_sharing_target_layer_name", None) is not None:
            raise ConfigError("economize's vLLM KIVI backend has no cross-layer KV sharing")
        if str(getattr(self, "attn_type", "decoder")).lower() not in ("decoder", "attentiontype.decoder"):
            raise ConfigError(f"economize's vLLM KIVI backend serves decoder self-attention only, not "
                              f"{self.attn_type}")
        self.kivi_ring: torch.Tensor | None = None
        self.kivi_state: torch.Tensor | None = None
        self._layout: CellLayout | None = None

    def fused_rope_kvcache_supported(self) -> bool:
        return False  # the cache write is KIVI's own (forward_includes_kv_cache_update)

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        super().process_weights_after_loading(act_dtype)
        self._allocate(act_dtype, torch.device("cuda", torch.cuda.current_device()))

    def _allocate(self, dtype: torch.dtype, device: torch.device) -> None:
        rows = self.kivi.max_num_seqs
        if rows < 1:
            raise ConfigError("economize's vLLM KIVI backend needs the engine's max_num_seqs")
        self.kivi_ring = torch.zeros(rows, self.num_kv_heads, self.kivi.ring, 2, self.head_size, dtype=dtype,
                                     device=device)
        self.kivi_state = torch.zeros(rows, self.num_kv_heads, 2, dtype=torch.int32, device=device)

    def forward(self, layer: torch.nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                kv_cache: torch.Tensor, attn_metadata: TritonAttentionMetadata | None, output: torch.Tensor,
                output_scale: torch.Tensor | None = None,
                output_block_scale: torch.Tensor | None = None) -> torch.Tensor:
        if attn_metadata is None:  # vLLM's profiling pass
            return output.fill_(0)
        if output_scale is not None or output_block_scale is not None:
            raise ConfigError("economize's vLLM KIVI backend has no quantized attention output")
        if (getattr(attn_metadata, "mm_prefix_range_tensor", None) is not None
                or getattr(attn_metadata, "rswa_window", None) is not None or attn_metadata.causal is not True):
            raise ConfigError("economize's vLLM KIVI backend serves causal attention without multimodal prefixes "
                              "or restricted windows only")
        if not hasattr(attn_metadata, "kivi_quantize"):
            raise ConfigError("economize's vLLM KIVI backend got metadata of another builder")
        from .kernels import kivi_attention, update_cache

        if self.kivi_ring is None or self.kivi_state is None:
            if torch.cuda.is_current_stream_capturing():
                raise ConfigError("economize's vLLM KIVI ring was not allocated before CUDA graph capture")
            self._allocate(query.dtype, query.device)
        assert self.kivi_ring is not None and self.kivi_state is not None
        if self._layout is None:
            self._layout = cell_layout(self.head_size, kv_cache.dtype, self.kivi)
        md = attn_metadata
        n = md.num_actual_tokens
        q = query[:n].view(n, self.num_heads, self.head_size)
        k = key[:n].view(n, self.num_kv_heads, self.head_size)
        v = value[:n].view(n, self.num_kv_heads, self.head_size)
        update_cache(k, v, kv_cache, self._layout, self.kivi.residual_length, self.kivi_ring, self.kivi_state,
                     md.kivi_req_idx, md.block_table, md.query_start_loc, md.seq_lens, md.kivi_quantize)
        kivi_attention(q, k, v, kv_cache, self._layout, self.kivi_ring, self.kivi_state, md.kivi_req_idx,
                       md.block_table, md.query_start_loc, md.seq_lens, md.max_query_len, md.kivi_keys, self.scale,
                       out=output.view(output.shape[0], self.num_heads, self.head_size),
                       query_lens=md.kivi_query_lens, softcap=self.logits_soft_cap or None, sinks=self.sinks,
                       tile_cache=md.kivi_tiles)
        return output


class EconomizeKIVIBackend(TritonAttentionBackend):
    """KIVI's compact paged cache and attention (registered as ``CUSTOM``)."""

    accept_output_buffer: ClassVar[bool] = True
    forward_includes_kv_cache_update: ClassVar[bool] = True

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[EconomizeKIVIImpl]:
        return EconomizeKIVIImpl

    @staticmethod
    def get_builder_cls() -> type[EconomizeKIVIMetadataBuilder]:
        return EconomizeKIVIMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        from vllm.v1.attention.backend import MultipleOf

        settings = SETTINGS.current()
        return [MultipleOf(settings.block_multiple if settings is not None else 16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        settings = SETTINGS.current()
        return block_size is None or block_size % (settings.block_multiple if settings is not None else 16) == 0

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        spec = super().customize_spec(spec)
        settings = SETTINGS.current()
        if settings is None or getattr(spec, "state_content_bytes", None) is not None or "MLA" in type(spec).__name__:
            return spec
        if spec.head_size_v != spec.head_size:
            raise ConfigError(f"economize's vLLM KIVI backend needs equal key and value head sizes, not "
                              f"{spec.head_size} / {spec.head_size_v}")
        return replace(spec, state_content_bytes=cell_layout(spec.head_size, spec.dtype, settings).size)

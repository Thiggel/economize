"""KIVI on vLLM (:mod:`economize.backends.vllm.kivi`): settings, the compact cell, its torch reference, plans and
backend hooks on CPU.

The Triton kernels are checked against the reference on a GPU in ``test_vllm_kivi_gpu.py``;
``test_vllm_serving_gpu.py`` decodes with the backend, compares it with the economize HF runtime and counts the
compact pages.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")

import economize
import economize.attention
from economize.backends import UnsupportedBackendError
from economize.backends.vllm import custom_attention, plugin
from economize.backends.vllm.kivi import BACKEND_PATH, CONFIG_KEY, _reference
from economize.backends.vllm.kivi.backend import (
    EconomizeKIVIBackend,
    EconomizeKIVIImpl,
    EconomizeKIVIMetadataBuilder,
)
from economize.backends.vllm.kivi.layout import SETTINGS, KIVISettings, cell_layout, settings_of
from economize.backends.vllm.serving import check_servable, support_table, to_vllm
from economize.backends.vllm.serving.base import V2_RUNNER_ENV
from economize.errors import ConfigError
from economize.techniques.eagle3 import Eagle3Config
from economize.techniques.early_exit import EarlyExitConfig
from economize.techniques.kv_evict.technique import KVEvictConfig
from economize.techniques.kv_kivi_fused import FusedKIVIConfig
from economize.techniques.kv_quant import KIVIConfig
from economize.techniques.kv_quant.kivi import fake_quantize
from economize.techniques.lookup import LookupConfig
from helpers import make_tiny_model


def _model(*configs: Any, **tiny: Any) -> Any:
    return economize.apply(make_tiny_model(seed=0, **tiny), *configs)


def _load(folder: Path, attn: str = "sdpa") -> Any:
    from transformers import AutoModelForCausalLM

    if attn == "economize":
        economize.attention.install()
    return AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation=attn).eval()


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny Qwen2 in a folder, which vLLM plans load the target from."""
    folder = tmp_path_factory.mktemp("tiny")
    make_tiny_model(seed=0).save_pretrained(folder)
    return folder


def _sliding(folder: Path) -> Any:
    model = make_tiny_model(seed=0)
    model.config.layer_types = ["full_attention", "sliding_attention"] * 3
    model.config.sliding_window = 24
    model.config.use_sliding_window = True
    model.save_pretrained(folder)
    return _load(folder)


# ---- settings and layout ----------------------------------------------------------------------------------------


def test_settings_validate_and_round_trip() -> None:
    settings = KIVISettings(bits=2, group_size=32, residual_length=128, num_layers=4, fused=True)
    assert settings_of({CONFIG_KEY: settings.as_config()}) == settings
    assert settings_of({}) is None
    assert settings.block_multiple == 32 and KIVISettings(4, 8, 8).block_multiple == 16
    assert settings.ring == 128 + 2
    engine = SimpleNamespace(additional_config={CONFIG_KEY: settings.as_config()},
                             speculative_config=SimpleNamespace(num_speculative_tokens=3),
                             scheduler_config=SimpleNamespace(max_num_seqs=8))
    parsed = settings_of(engine)
    assert parsed is not None and (parsed.speculative_tokens, parsed.max_num_seqs, parsed.ring) == (3, 8, 136)
    for bad in ({"bits": 3}, {"group_size": 24, "residual_length": 48}, {"residual_length": 48}):
        with pytest.raises(ConfigError):
            KIVISettings(**{"bits": 2, "group_size": 32, "residual_length": 128, **bad})


def test_cells_are_compact() -> None:
    """Qwen2.5-0.5B's head (64 channels) at 4 bits in groups of 16, and at 2 bits in groups of 32."""
    layout = cell_layout(64, torch.bfloat16, KIVISettings(4, 16, 32))
    assert (layout.off_vc, layout.off_vs, layout.off_vz, layout.off_ka, layout.key_aux) == (32, 64, 80, 96, 8)
    assert (layout.end, layout.size, layout.dense_size) == (128, 128, 256)
    half = cell_layout(64, torch.float16, KIVISettings(4, 16, 32))
    assert half.aux_size == 2 and half.size == 96  # fp16 scales and zero points in an fp16 cache
    assert cell_layout(64, torch.float32, KIVISettings(4, 16, 32)).dense_size == 4 * 128
    two = cell_layout(64, torch.bfloat16, KIVISettings(2, 32, 128))
    assert (two.size, two.dense_size) == (64, 256)
    assert two.key_aux * two.group_size >= 2 * two.head_size
    small = cell_layout(16, torch.float32, KIVISettings(4, 32, 32))
    assert small.value_group == 16 and small.size % 16 == 0  # a value group wider than the head: one per token
    for head in (48, 8):
        with pytest.raises(ConfigError, match="power-of-two head size"):
            cell_layout(head, torch.bfloat16, KIVISettings(2, 32, 128))


def test_frontiers_follow_economize_kivi() -> None:
    assert _reference.frontiers(0, 32) == (0, 0)
    assert _reference.frontiers(31, 32) == (0, 0)
    assert _reference.frontiers(33, 32) == (32, 1)
    assert _reference.frontiers(100, 32) == (96, 68)


def _grouped_keys(keys: torch.Tensor, g: int, bits: int) -> torch.Tensor:
    heads, tokens, dim = keys.shape
    return fake_quantize(keys.reshape(heads, tokens // g, g, dim), bits, dim=2).reshape(keys.shape)


def _grouped_values(values: torch.Tensor, vg: int, bits: int) -> torch.Tensor:
    heads, tokens, dim = values.shape
    return fake_quantize(values.reshape(heads, tokens, dim // vg, vg), bits, dim=3).reshape(values.shape)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(("dim", "group"), [(32, 32), (64, 16), (128, 32), (16, 32)])
def test_cells_hold_economize_kivi_numbers(bits: int, dtype: torch.dtype, dim: int, group: int) -> None:
    """The compact cells decode to economize's HF KIVI numbers; tokens above the frontiers keep no bytes."""
    generator = torch.Generator().manual_seed(bits * dim + group)
    heads, tokens = 2, 3 * group + 5
    kf, vf = _reference.frontiers(tokens, group)
    keys = (torch.randn(tokens, heads, dim, generator=generator) * 3).to(dtype)
    values = torch.randn(tokens, heads, dim, generator=generator).to(dtype)
    layout = cell_layout(dim, dtype, KIVISettings(bits, group, group))
    cells = _reference.encode(keys, values, kf, vf, layout)
    assert cells.shape == (heads, tokens, layout.size) and cells.dtype == torch.uint8
    got_k, got_v = _reference.decode(cells, kf, vf, layout, dtype)
    want_k = _grouped_keys(keys.transpose(0, 1)[:, :kf], group, bits)
    want_v = _grouped_values(values.transpose(0, 1)[:, :vf], layout.value_group, bits)
    assert torch.equal(got_k, want_k) and torch.equal(got_v, want_v)
    assert not cells[:, kf:, layout.off_kc:layout.off_vc].any() and not cells[:, kf:, layout.off_ka:].any()
    assert not cells[:, vf:, layout.off_vc:layout.off_ka].any()
    visible_k, visible_v = _reference.visible(keys, values, kf, vf, layout)
    assert torch.equal(visible_k[kf:], keys[kf:]) and torch.equal(visible_v[vf:], values[vf:])
    assert torch.equal(visible_k[:kf].transpose(0, 1), want_k)


# ---- plans ------------------------------------------------------------------------------------------------------


def test_plan_serves_kivi_on_the_custom_backend(tiny_dir: Path, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(V2_RUNNER_ENV, raising=False)
    plan = to_vllm(economize.apply(_load(tiny_dir), KIVIConfig()), tmp_path / "out")
    assert plan.techniques == {"kivi": "plugin"}
    assert plan.engine["attention_backend"] == "CUSTOM"
    assert plan.engine["enable_prefix_caching"] is False and plan.engine["enable_chunked_prefill"] is False
    assert plan.engine["block_size"] == 32  # lcm(16, group_size 32)
    assert plan.engine["additional_config"][CONFIG_KEY] == {"bits": 2, "group_size": 32, "residual_length": 128,
                                                            "layers": [], "num_layers": 6, "fused": False}
    assert plan.env[V2_RUNNER_ENV] == "1"
    assert "kv_cache_dtype" not in plan.engine
    assert any("pages hold only" in note for note in plan.notes["kivi"])


def test_plan_serves_kivi_fused_on_the_same_backend(tiny_dir: Path, tmp_path: Path) -> None:
    config = FusedKIVIConfig(bits=4, group_size=16, residual_length=32, layers=(1, 2, 3, 4, 5, 6))
    plan = to_vllm(economize.apply(_load(tiny_dir, "economize"), config), tmp_path / "out")
    assert plan.techniques == {"kivi_fused": "plugin"}
    assert plan.engine["block_size"] == 16 and plan.engine["attention_backend"] == "CUSTOM"
    entry = plan.engine["additional_config"][CONFIG_KEY]
    assert entry["fused"] is True and entry["layers"] == [] and entry["bits"] == 4  # every layer listed


def test_kivi_with_a_self_drafter(tiny_dir: Path, tmp_path: Path) -> None:
    model = economize.apply(_load(tiny_dir), KIVIConfig(), EarlyExitConfig(exit_layer=3))
    plan = to_vllm(model, tmp_path / "out", num_speculative_tokens=3)
    assert plan.engine["attention_backend"] == "CUSTOM" and plan.speculative is not None
    assert any("draft passes write only the ring" in note for note in plan.notes["kivi"])


@pytest.mark.parametrize(("other", "match"), [
    (Eagle3Config(), "'eagle3' drafter"),
    (LookupConfig(max_ngram=4, min_ngram=2), "'lookup' drafter"),
], ids=["eagle3", "lookup"])
def test_other_drafters_are_refused(other: Any, match: str) -> None:
    with pytest.raises(UnsupportedBackendError, match=match):
        check_servable(_model(KIVIConfig(), other))


def test_eviction_is_refused_before_serving() -> None:
    """KIVI and eviction do not combine on any runtime: ``apply`` refuses the pair, so it never reaches a plan."""
    with pytest.raises(economize.IncompatibleTechniquesError, match="no single entry has a code of its own"):
        _model(KIVIConfig(), KVEvictConfig(recent=32))


def test_layer_subsets_are_refused() -> None:
    with pytest.raises(UnsupportedBackendError, match="quantizes every layer"):
        check_servable(_model(KIVIConfig(layers=(1, 3))))


def test_sliding_layers_are_refused(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedBackendError, match=r"layer 2 is a 'sliding' layer"):
        check_servable(economize.apply(_sliding(tmp_path / "sliding"), KIVIConfig()))


def test_odd_groups_and_small_heads_are_refused() -> None:
    with pytest.raises(UnsupportedBackendError, match="power-of-two group_size"):
        check_servable(_model(KIVIConfig(group_size=24, residual_length=48)))
    with pytest.raises(UnsupportedBackendError, match=r"head size 8.*at least 16"):
        check_servable(_model(KIVIConfig(), heads=8))


def test_the_v1_runner_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(V2_RUNNER_ENV, "0")
    with pytest.raises(UnsupportedBackendError, match="V2 model runner"):
        check_servable(_model(KIVIConfig()))


def test_support_table_and_plugin_step() -> None:
    rows = {row[0]: row for row in support_table(["kivi", "kivi_fused"])}
    assert rows["kivi"][1:3] == ("kv_cache", "plugin") and rows["kivi_fused"][1:3] == ("kv_cache", "plugin")
    assert "kivi extension" in [name for name, _ in plugin._steps()]


# ---- backend hooks ----------------------------------------------------------------------------------------------


def test_install_registers_the_custom_backend() -> None:
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.attention.backends.registry import _ATTN_OVERRIDES, AttentionBackendEnum

    from economize.backends.vllm.kivi import install

    previous = _ATTN_OVERRIDES.get(AttentionBackendEnum.CUSTOM)
    try:
        install()
        assert _ATTN_OVERRIDES[AttentionBackendEnum.CUSTOM] == custom_attention.DISPATCH_PATH
        selected = custom_attention.resolve({CONFIG_KEY: KIVISettings(2, 32, 128).as_config()})
        assert selected is not None and selected.path == BACKEND_PATH
        assert resolve_obj_by_qualname(selected.path) is EconomizeKIVIBackend
        assert EconomizeKIVIBackend.get_name() == "CUSTOM"
    finally:
        if previous is None:
            _ATTN_OVERRIDES.pop(AttentionBackendEnum.CUSTOM, None)
        else:
            _ATTN_OVERRIDES[AttentionBackendEnum.CUSTOM] = previous


def test_spec_pages_hold_only_the_compact_cells() -> None:
    """vLLM sizes its pages, and so ``num_gpu_blocks``, from the compact cell."""
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    settings = KIVISettings(2, 32, 128)
    SETTINGS.bind({CONFIG_KEY: settings.as_config()})
    dense = FullAttentionSpec(block_size=32, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    compact = EconomizeKIVIBackend.customize_spec(dense)
    size = cell_layout(64, torch.bfloat16, settings).size
    assert compact.state_content_bytes == size and compact.page_size_bytes == 2 * 32 * size
    assert dense.page_size_bytes == 4 * compact.page_size_bytes  # 2-bit codes with their scales: a quarter
    assert EconomizeKIVIBackend.customize_spec(compact) == compact
    assert EconomizeKIVIBackend.supports_block_size(32) and not EconomizeKIVIBackend.supports_block_size(16)
    (multiple,) = EconomizeKIVIBackend.get_supported_kernel_block_sizes()
    assert multiple.base == 32
    with pytest.raises(ConfigError, match="equal key and value head sizes"):
        EconomizeKIVIBackend.customize_spec(
            FullAttentionSpec(block_size=32, num_kv_heads=2, head_size=64, head_size_v=32, dtype=torch.bfloat16))


def _builder(rows: int = 4) -> EconomizeKIVIMetadataBuilder:
    builder = object.__new__(EconomizeKIVIMetadataBuilder)
    builder.kivi = KIVISettings(2, 32, 128, max_num_seqs=rows)
    builder.kivi_req_idx = torch.full((rows,), -1, dtype=torch.int32)
    return builder


def _common(req_idx: list[int] | None, query_lens: list[int]) -> SimpleNamespace:
    starts = np.concatenate([[0], np.cumsum(query_lens)]).astype(np.int32)
    return SimpleNamespace(req_idx=None if req_idx is None else np.asarray(req_idx, dtype=np.int32),
                           num_reqs=len(query_lens), max_seq_len=40, max_query_len=max(query_lens),
                           query_start_loc_cpu=torch.from_numpy(starts))


def test_builder_copies_the_request_index(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder

    monkeypatch.setattr(TritonAttentionMetadataBuilder, "build",
                        lambda self, prefix, common, fast_build=False: SimpleNamespace())
    builder = _builder()
    meta = builder.build(0, _common([2, 0], [1, 1]))
    assert meta.kivi_quantize and meta.kivi_keys == 40 and meta.kivi_query_lens is None
    assert builder.kivi_req_idx.tolist() == [2, 0, -1, -1]  # -1: padded rows, which the kernels skip
    prompt = builder.build(0, _common([1], [100]))
    assert prompt.kivi_query_lens.tolist() == [100]  # long prompts launch only their own row tiles
    with pytest.raises(ConfigError, match="request index 4 outside"):
        builder.build(0, _common([4], [1]))
    with pytest.raises(ConfigError, match="per-request index"):
        builder.build(0, _common(None, [1]))
    with pytest.raises(ConfigError, match="cascade"):
        builder.build(8, _common([0], [1]))
    drafter = _builder()
    custom_attention.mark_draft_builders([[SimpleNamespace(metadata_builders=[drafter])]])
    assert not drafter.build(0, _common(None, [1])).kivi_quantize  # draft passes only write the ring
    assert drafter.kivi_req_idx.tolist() == [-1] * 4


def test_impl_refuses_layer_subsets_and_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    def init(self: Any, sliding: tuple[int, int] = (-1, -1)) -> None:
        self.alibi_slopes, self.sliding_window, self.attn_type = None, sliding, "decoder"

    monkeypatch.setattr(TritonAttentionImpl, "__init__", init)
    SETTINGS.bind({CONFIG_KEY: KIVISettings(2, 32, 128).as_config()})
    impl = EconomizeKIVIImpl()
    assert impl.kivi_ring is None and not impl.fused_rope_kvcache_supported()
    with pytest.raises(ConfigError, match="sliding-window"):
        EconomizeKIVIImpl(sliding=(7, 0))
    SETTINGS.bind({CONFIG_KEY: KIVISettings(2, 32, 128, layers=frozenset({1})).as_config()})
    with pytest.raises(ConfigError, match="quantizes every layer"):
        EconomizeKIVIImpl()

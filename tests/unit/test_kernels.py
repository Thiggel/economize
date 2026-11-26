"""Fused decode kernels (``economize.kernels``): the swaps are reversible and fall back to the reference code on CPU,
the rotary kernel is bitwise equal to ``transformers``, the norm kernel agrees with every registered class to the last
bit of the float32 statistic, and fused decoding (plain and speculative, eager and graphed) emits the greedy tokens.

The CUDA tests run with ``-m gpu``.
"""

from __future__ import annotations

import copy
import importlib

import pytest
import torch

import economize
from economize import DecodeConfig, JumpConfig
from economize.kernels import (
    NORM_KERNELS,
    ROPE_SITES,
    fuse,
    fuse_norm,
    installed_rope_sites,
    is_fused,
    unfuse,
    unfuse_norm,
    uninstall_rope,
)
from economize.modules.norm import RMSNorm
from helpers import VOCAB, make_family_model, make_tiny_model, perturb, reference_greedy

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

#: The module of each registered norm class.
NORM_CLASSES = {
    "Gemma4RMSNorm": "transformers.models.gemma4.modeling_gemma4",
    "GemmaRMSNorm": "transformers.models.gemma.modeling_gemma",
    "Gemma2RMSNorm": "transformers.models.gemma2.modeling_gemma2",
    "Gemma3RMSNorm": "transformers.models.gemma3.modeling_gemma3",
    "LlamaRMSNorm": "transformers.models.llama.modeling_llama",
    "MistralRMSNorm": "transformers.models.mistral.modeling_mistral",
    "Qwen2RMSNorm": "transformers.models.qwen2.modeling_qwen2",
    "Qwen3RMSNorm": "transformers.models.qwen3.modeling_qwen3",
    "Olmo2RMSNorm": "transformers.models.olmo2.modeling_olmo2",
    "RMSNorm": "economize.modules.norm",
}


@pytest.fixture(autouse=True)
def _restore_rope():
    yield
    uninstall_rope()


def _norm(name: str, n: int, dtype: torch.dtype, device: str, **kwargs: object) -> torch.nn.Module:
    module_path = NORM_CLASSES[name]
    cls = getattr(importlib.import_module(module_path), name)
    norm = cls(n, eps=1e-6, **kwargs).to(device=device, dtype=dtype)
    weight = getattr(norm, "weight", None)
    if weight is not None:
        with torch.no_grad():
            weight.copy_(torch.randn_like(weight) * 0.5 + (0.0 if "Gemma" in name and name != "Gemma4RMSNorm" else 1.0))
    return norm


def test_every_registered_norm_class_is_covered_here() -> None:
    assert set(NORM_KERNELS.names()) == set(NORM_CLASSES)


@torch.no_grad()
def test_fuse_on_cpu_falls_back_and_unfuse_restores() -> None:
    model = make_tiny_model()
    prompt = torch.randint(3, VOCAB, (9,), generator=torch.Generator().manual_seed(0))
    expected = model(prompt.view(1, -1)).logits
    report = fuse(model)
    # six layers with two norms each, plus the final norm
    assert report.norms == {"Qwen2RMSNorm": 13}
    assert "qwen2" in report.rope_sites and "qwen2" in installed_rope_sites()
    assert fuse(model).norms == {}  # idempotent
    assert torch.equal(model(prompt.view(1, -1)).logits, expected)
    assert unfuse(model) == 13
    assert not any(is_fused(m) for m in model.modules())
    assert installed_rope_sites() == []
    assert torch.equal(model(prompt.view(1, -1)).logits, expected)


def test_deepcopy_keeps_the_copy_fused_and_bound_to_itself() -> None:
    norm = RMSNorm(8)
    assert fuse_norm(norm) and not fuse_norm(norm)
    twin = copy.deepcopy(norm)
    assert is_fused(twin)
    assert twin.forward.__self__ is twin
    assert unfuse_norm(twin) and not is_fused(twin) and is_fused(norm)


def test_unregistered_modules_are_left_alone() -> None:
    assert not fuse_norm(torch.nn.LayerNorm(8))
    assert not fuse_norm(torch.nn.Linear(8, 8))


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("name", sorted(NORM_CLASSES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("width", [64, 5376])
@torch.no_grad()
def test_fused_norm_matches_the_class(name: str, dtype: torch.dtype, width: int) -> None:
    module_path = NORM_CLASSES[name]
    try:
        importlib.import_module(module_path)
    except ImportError:
        pytest.skip(f"{module_path} is not in this transformers")
    variants = [{}] + ([{"with_scale": False}] if name == "Gemma4RMSNorm" else [])
    for kwargs in variants:
        norm = _norm(name, width, dtype, "cuda", **kwargs)
        x = (torch.randn(3, 5, width, device="cuda") * 3).to(dtype)
        expected = norm(x)
        assert fuse_norm(norm)
        got = norm(x)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        if dtype == torch.float32:
            torch.testing.assert_close(got, expected, rtol=2e-6, atol=1e-6)
        else:
            # only the order of the float32 sum of squares differs: a few elements round to the neighbour
            equal = (got == expected).float().mean().item()
            assert equal > 0.98, equal
            torch.testing.assert_close(got.float(), expected.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("unsqueeze_dim", [1, 2])
@torch.no_grad()
def test_fused_rope_is_bitwise_equal(dtype: torch.dtype, unsqueeze_dim: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    for dim in (8, 256, 512):
        heads, seq = 4, 7
        shape = (2, heads, seq, dim) if unsqueeze_dim == 1 else (2, seq, heads, dim)
        q = (torch.randn(shape, device="cuda", generator=generator) * 4).to(dtype)
        k = (torch.randn(shape, device="cuda", generator=generator) * 4).to(dtype)
        angles = torch.randn(2, seq, dim, device="cuda", generator=generator) * 3
        cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
        cos[..., dim // 4 : dim // 2] = 1  # Gemma 4's proportional rotary leaves dimensions unrotated
        sin[..., dim // 4 : dim // 2] = 0
        for site_name, args in (("gemma4", (q, cos, sin)), ("llama", (q, k, cos, sin))):
            module = importlib.import_module(ROPE_SITES.get(site_name).module)
            expected = module.apply_rotary_pos_emb(*args, unsqueeze_dim=unsqueeze_dim)
            economize.kernels.install_rope([site_name])
            got = module.apply_rotary_pos_emb(*args, unsqueeze_dim=unsqueeze_dim)
            economize.kernels.uninstall_rope([site_name])
            if isinstance(expected, tuple):
                assert all(torch.equal(g, e) for g, e in zip(got, expected))
            else:
                assert torch.equal(got, expected)
        # a non-contiguous query (a transposed projection) takes the strided path
        qt = q.transpose(1, 2).contiguous().transpose(1, 2)
        module = importlib.import_module(ROPE_SITES.get("gemma4").module)
        expected = module.apply_rotary_pos_emb(qt, cos, sin, unsqueeze_dim=unsqueeze_dim)
        economize.kernels.install_rope(["gemma4"])
        assert torch.equal(module.apply_rotary_pos_emb(qt, cos, sin, unsqueeze_dim=unsqueeze_dim), expected)


def _prompts(n: int = 3) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    return [torch.randint(3, VOCAB, (length,), generator=generator).cuda() for length in (13, 5, 9)[:n]]


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("graphs", [False, True])
@torch.no_grad()
def test_fused_plain_and_speculative_decoding_are_greedy(graphs: bool) -> None:
    base = make_tiny_model().cuda()
    model = economize.apply(base, JumpConfig(target_layer=2, source_layer=4))
    perturb(model.techniques["jump"], 0.05)
    prompts = _prompts()
    greedy = [reference_greedy(base, p, 16).tolist() for p in prompts]
    report = fuse(model)
    assert report.norms["Qwen2RMSNorm"] >= 13
    for decoding in (DecodeConfig(cuda_graphs=graphs), DecodeConfig(cycle_length=3, cuda_graphs=graphs)):
        for prompt, expected in zip(prompts, greedy):
            assert model.decode(prompt, 16, decoding=decoding).tokens.tolist() == expected
        results = model.decode_batch(prompts, 16, decoding=decoding)
        assert [r.tokens.tolist() for r in results] == greedy


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("family", ["gemma4", "llama", "qwen3", "olmo2"])
@torch.no_grad()
def test_fused_family_decoding_is_greedy(family: str) -> None:
    base = make_family_model(family).cuda()
    model = economize.attach(base, economize.Checkpoint([], {}))
    prompt = _prompts(1)[0]
    expected = reference_greedy(base, prompt, 12).tolist()
    assert sum(fuse(model).norms.values()) > 0
    for decoding in (DecodeConfig(cycle_length=1), DecodeConfig(cycle_length=1, cuda_graphs=True)):
        assert model.decode(prompt, 12, decoding=decoding, stop=[]).tokens.tolist() == expected

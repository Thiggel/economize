"""``kivi_fused``: the packed KIVI cache whose codes the ``"economize"`` attention kernel reads.

The oracles are ``kivi`` with the same settings and the in-place reference of the tests (:mod:`kv_reference`). The
cache holds only codes, fp16 scales and zero points and a short full-precision ring; the tests measure its bytes. On
CPU every pass dequantizes the codes into a transient dense copy, so the tokens equal those of ``kivi``; on a GPU
(``-m gpu``) the packed kernel reproduces the dense kernel bit for bit, which the tests check on the tokens and on
the path log.
"""

from __future__ import annotations

import pytest
import torch

import economize
from economize import DecodeConfig, JumpConfig
from economize.attention import install, kernel_usage
from economize.errors import IncompatibleTechniquesError
from economize.runtime import phase
from economize.techniques.kv_kivi_fused import FusedKIVIConfig
from economize.techniques.kv_quant import FP8KVConfig, KIVIConfig, PackedKIVICache
from helpers import VOCAB, make_tiny_model, perturb
from kv_reference import use_reference_kivi

# The tiny model has head dim 16: groups of 8 tokens / channels and a residual of 8 tokens quantize most of a
# 16-token generation after prompts of 5 to 13 tokens.
SETTINGS = {"group_size": 8, "residual_length": 8}


def _prompts(device: str) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(5)
    return [torch.randint(3, VOCAB, (n,), generator=generator).to(device) for n in (13, 5, 9)]


def _greedy(attn: str, config: object, device: str, decoding: DecodeConfig, jump: bool = False) -> list[list[int]]:
    configs = [config]
    if jump:
        configs.insert(0, JumpConfig(target_layer=2, source_layer=4))
    model = economize.apply(make_tiny_model(attn).to(device), *configs)
    if jump:
        perturb(model.techniques["jump"], 0.05)
    out = [r.tokens.tolist() for r in model.decode_batch(_prompts(device), 16, decoding=decoding)]
    model.detach()
    return out


def test_needs_a_kernel_that_reads_kivi_codes() -> None:
    with pytest.raises(IncompatibleTechniquesError, match="kivi"):
        economize.apply(make_tiny_model("sdpa"), FusedKIVIConfig())


def test_is_exclusive_with_other_kv_quantizers() -> None:
    install()
    for other in (KIVIConfig(), FP8KVConfig()):
        with pytest.raises(IncompatibleTechniquesError):
            economize.apply(make_tiny_model("economize"), FusedKIVIConfig(), other)


@torch.no_grad()
@pytest.mark.parametrize("bits", [2, 4])
def test_cpu_fallback_decodes_like_kivi(bits: int) -> None:
    install()
    decoding = DecodeConfig(cycle_length=1)
    expected = _greedy("sdpa", KIVIConfig(bits=bits, **SETTINGS), "cpu", decoding)
    assert _greedy("economize", FusedKIVIConfig(bits=bits, **SETTINGS), "cpu", decoding) == expected


def _logits(model: economize.EfficientModel, name: str, seq: torch.Tensor, slots: int = 64):
    """Teacher-forced logits of ``seq`` (a prompt of 8 tokens, then one token per pass) through a new cache of the
    technique ``name``, and that cache."""
    runner = model.runner
    cache = model.techniques[name].wrap_cache(runner.new_cache(slots))
    with phase("prefill"):
        context = runner.context(cache, torch.arange(8)[None], trusted=True)
        out = [runner.logits(runner.forward(seq[:, :8], context).final)[0]]
    for t in range(8, seq.shape[1]):
        with phase("decode"):
            ctx = runner.context(cache, torch.tensor([[t]]), trusted=True)
            out.append(runner.logits(runner.forward(seq[:, t : t + 1], ctx).final)[0])
    return torch.cat(out).float(), cache


@torch.no_grad()
def test_the_cache_holds_only_codes_scales_and_the_ring() -> None:
    """No dense buffer exists behind the codes: the inner cache allocates nothing for a covered layer, and the bytes
    the cache holds are a fraction of the dense cache's."""
    install()
    slots, residual, headroom = 1024, 8, 8
    model = economize.apply(
        make_tiny_model("economize").to(torch.bfloat16),
        FusedKIVIConfig(bits=2, group_size=8, residual_length=residual, headroom=headroom),
    )
    seq = torch.randint(3, VOCAB, (1, 40), generator=torch.Generator().manual_seed(3))
    _, cache = _logits(model, "kivi_fused", seq, slots)
    assert isinstance(cache, PackedKIVICache) and cache.reads_packed
    assert cache.inner.keys == {} and cache.inner.values == {}
    dense = 6 * 2 * 2 * cache.num_slots * 16 * 2  # 6 layers, K and V, 2 KV heads of width 16, bf16
    # 2-bit codes are 1/8 of bf16, the fp16 scale and zero point of every group of 8 add 1/4, the ring a little
    assert cache.allocated_bytes() < (2 / 16 + 2 / 8 + 0.02) * dense
    model.detach()


@torch.no_grad()
def test_decodes_like_the_in_place_reference() -> None:
    """The logits equal those of KIVI quantized in place in dense buffers (the reference of the tests)."""
    install()
    seq = torch.randint(3, VOCAB, (1, 40), generator=torch.Generator().manual_seed(4))
    fused = economize.apply(make_tiny_model("economize"), FusedKIVIConfig(bits=2, headroom=8, **SETTINGS))
    got, _ = _logits(fused, "kivi_fused", seq)
    fused.detach()
    reference = economize.apply(make_tiny_model("sdpa"), KIVIConfig(bits=2, **SETTINGS))
    use_reference_kivi(reference)
    want, _ = _logits(reference, "kivi", seq)
    reference.detach()
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("cycle", [1, 4])
@torch.no_grad()
def test_gpu_kernel_decodes_like_kivi(bits: int, cycle: int) -> None:
    install()
    decoding = DecodeConfig(cycle_length=cycle)
    dense = _greedy("economize", KIVIConfig(bits=bits, **SETTINGS), "cuda", decoding, jump=cycle > 1)
    assert dense == _greedy("sdpa", KIVIConfig(bits=bits, **SETTINGS), "cuda", decoding, jump=cycle > 1)
    kernel_usage(reset=True)
    got = _greedy("economize", FusedKIVIConfig(bits=bits, **SETTINGS), "cuda", decoding, jump=cycle > 1)
    assert got == dense
    paths = {row["path"] for row in kernel_usage(reset=True)}
    assert "kernel_kivi" in paths

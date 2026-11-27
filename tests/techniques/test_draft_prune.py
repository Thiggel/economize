"""Drafter-only N:M pruning (``draft_prune``): masks, shared and LoRA weights left alone, exact restore, lossless
decoding, refusals and the semi-structured storage path."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import economize
from economize import DecodeConfig
from economize.core.metadata import Family, Saving, TechniqueInfo
from economize.core.technique import Capability, Technique
from economize.errors import ConfigError, IncompatibleTechniquesError
from economize.techniques.draft_prune import DraftPruneConfig, DraftPruneTechnique, prune_draft
from economize.techniques.eagle3 import Eagle3Config
from economize.techniques.early_exit import EarlyExitConfig
from economize.techniques.prune import check_nm
from economize.techniques.prune.semi_structured import semi_structured_available
from helpers import VOCAB, make_tiny_model, perturb, reference_greedy
from references import MaskedDraftPruneConfig

MASKED = MaskedDraftPruneConfig(semi_structured=False)


class _StubDrafter(Technique):
    """A drafter with its own predictor, a LoRA factor and a linear map shared with the base model."""

    name = "stub"
    capabilities = Capability.DRAFTER
    info = TechniqueInfo(family=Family.DRAFTING, saves=Saving.LATENCY, lossless=True, trainable=("predictor",))

    def __init__(self, shared: nn.Linear) -> None:
        nn.Module.__init__(self)  # no config or adapter to validate
        self.config = None
        self.predictor = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64), nn.Linear(6, 4))
        self.lora_A = nn.Linear(64, 8, bias=False)
        self.shared = shared


@pytest.fixture
def drafter(tiny2) -> _StubDrafter:
    torch.manual_seed(0)
    return _StubDrafter(tiny2.model.layers[0].self_attn.q_proj)


def _weights(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def test_config_validation() -> None:
    assert DraftPruneConfig().pattern == "2:4" and DraftPruneConfig().semi_structured
    assert MaskedDraftPruneConfig(n=1, m=4, semi_structured=False).as_prune_config().sparsity == "1:4"
    for bad in (dict(n=4, m=4), dict(n=0), dict(score="wanda"), dict(score="nope"), dict(n=1, m=4),
                dict(semi_structured_kernel="nope"), dict(targets=())):
        with pytest.raises(ConfigError):
            DraftPruneConfig(**bad)


def test_technique_metadata() -> None:
    info = DraftPruneTechnique.info
    assert info.family is Family.DRAFT_COMPRESSION and info.lossless and info.requires == (Family.DRAFTING,)
    assert DraftPruneTechnique.capabilities == Capability.NONE and DraftPruneTechnique.order == 100
    assert DraftPruneTechnique.weight_storage_for(DraftPruneConfig()) is None  # the base weights are untouched
    assert DraftPruneTechnique.simulation_for(DraftPruneConfig()) is None
    assert DraftPruneTechnique.simulation_for(MASKED) is not None  # the test-only masked reference
    for kwargs in ({"semi_structured_kernel": "dense"}, {"semi_structured": False}, {"n": 4, "m": 8}):
        with pytest.raises(ConfigError):
            DraftPruneConfig(**kwargs)  # a user config never keeps masked dense drafter weights


def test_attach_prunes_own_maps_and_detach_restores_exactly(tiny2, adapter_of, drafter, attach_context,
                                                             held_out) -> None:
    adapter = adapter_of(tiny2)
    technique = DraftPruneTechnique(MASKED, adapter)
    with pytest.raises(IncompatibleTechniquesError):
        technique.check_compatible([])
    technique.check_compatible([drafter])
    base_logits, before = tiny2(held_out).logits, _weights(drafter)
    trainable = {name: p.requires_grad for name, p in drafter.named_parameters()}
    technique.attach(tiny2, adapter, attach_context(techniques=(drafter,)))
    summary = technique.summary
    assert summary["modules"] == 2 and summary["skipped"] == ["predictor.3"]  # 6 inputs: no whole group of 4
    assert summary["sparsity"] == pytest.approx(0.5) and summary["storage"] == "masked_dense"
    for index in (0, 2):
        weight = drafter.predictor[index].weight
        assert check_nm(weight, 2, 4) and not weight.requires_grad
        kept = weight != 0  # the largest two magnitudes of every group survive unchanged
        assert torch.equal(weight[kept], before[f"predictor.{index}.weight"][kept])
    assert torch.equal(drafter.predictor[3].weight, before["predictor.3.weight"])
    assert torch.equal(drafter.shared.weight, before["shared.weight"])
    assert torch.equal(drafter.lora_A.weight, before["lora_A.weight"])
    assert torch.equal(tiny2(held_out).logits, base_logits)  # the verified base model is untouched
    technique.detach()
    for name, p in drafter.named_parameters():
        assert torch.equal(p, before[name]) and p.requires_grad == trainable[name], name


def test_prune_draft_restores_on_failure(drafter, monkeypatch) -> None:
    from economize.techniques.draft_prune import technique as module

    before = _weights(drafter)
    linears = {"a": drafter.predictor[0], "b": drafter.predictor[2]}
    calls = []

    def failing(*args: object, **kwargs: object) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("conversion failed")

    monkeypatch.setattr(module, "to_semi_structured", failing)
    monkeypatch.setattr(module, "check_storable", lambda *args: None)
    with pytest.raises(RuntimeError, match="conversion failed"):
        prune_draft(linears, DraftPruneConfig(semi_structured_kernel="default"))
    assert all(torch.equal(p, before[name]) for name, p in drafter.named_parameters())


def test_storage_is_checked_before_any_weight_changes(drafter) -> None:
    if semi_structured_available():
        pytest.skip("the fp32 CPU weights are refused only without a usable GPU path")
    before = _weights(drafter)
    with pytest.raises(ConfigError, match="needs a CUDA GPU"):
        prune_draft({"a": drafter.predictor[0]}, DraftPruneConfig())
    assert all(torch.equal(p, before[name]) for name, p in drafter.named_parameters())


def test_drafters_without_own_modules_are_refused() -> None:
    assert economize.compatible("draft_prune", "eagle3")
    for drafter in ("lookup", "layer_skip", "draft_model"):
        assert "no drafter modules" in str(economize.incompatibility("draft_prune", drafter))
    with pytest.raises(IncompatibleTechniquesError):
        economize.apply(make_tiny_model(), MASKED)  # no drafter at all


@pytest.mark.parametrize("drafter", ["early_exit", "eagle3"])
def test_spec_decoding_with_a_pruned_drafter_is_lossless(drafter: str) -> None:
    base = make_tiny_model()
    reference = {k: v.clone() for k, v in base.state_dict().items()}
    config = EarlyExitConfig(exit_layer=3, adaptation="full") if drafter == "early_exit" else Eagle3Config()
    model = economize.apply(base, config, MASKED, decoding=DecodeConfig(cycle_length=4))
    perturb(model.techniques[drafter], 0.05, seed=1)
    assert model.techniques["draft_prune"].summary["modules"] > 0
    assert all(torch.equal(v, reference[k]) for k, v in base.state_dict().items())
    generator = torch.Generator().manual_seed(1)
    for length in (12, 7):
        prompt = torch.randint(1, VOCAB, (length,), generator=generator)
        assert torch.equal(model.decode(prompt, 20).tokens, reference_greedy(base, prompt, 20))
    model.detach()


@pytest.mark.skipif(not semi_structured_available(), reason="semi-structured storage needs a CUDA GPU of sm80+")
@pytest.mark.parametrize("kernel", ["default", "auto"])
def test_semi_structured_storage_matches_the_masked_dense_weights(kernel: str) -> None:
    torch.manual_seed(0)
    stored = nn.Sequential(nn.Linear(256, 512), nn.Linear(512, 256)).cuda().to(torch.bfloat16)
    masked = nn.Sequential(nn.Linear(256, 512), nn.Linear(512, 256)).cuda().to(torch.bfloat16)
    masked.load_state_dict(stored.state_dict())
    prune_draft(dict(masked.named_children()), MASKED)
    summary = prune_draft(dict(stored.named_children()), DraftPruneConfig(semi_structured_kernel=kernel))
    assert summary["storage"] == kernel and summary["modules"] == 2
    if kernel == "default":
        from torch.sparse import SparseSemiStructuredTensor

        assert all(isinstance(m.weight, SparseSemiStructuredTensor) for m in stored)
    inputs = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        torch.testing.assert_close(stored(inputs), masked(inputs), atol=2e-2, rtol=2e-2)

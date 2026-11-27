"""Hierarchical drafting: a draft LM that is itself accelerated by an economize technique, lossless for any inner."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_drafter_draft_model import truncated

import economize
from economize import ConfigError, DecodeConfig
from economize.arch import adapter_for
from economize.core.config import TechniqueConfig
from economize.core.technique import TECHNIQUES
from economize.decoding import CostLog, DraftRequest, FixedLength, GreedyVerifier
from economize.decoding.selectors import GreedySelector
from economize.techniques.draft_model import CATCHUP, DraftModelConfig
from economize.techniques.draft_model_hier import (
    HierDraftModelConfig,
    HierDraftModelDrafter,
    HierDraftModelTechnique,
    nested_module,
    parse_inner,
)
from economize.techniques.eagle3 import Eagle3Config
from economize.techniques.early_exit import EarlyExitConfig
from economize.techniques.jump import JumpConfig
from economize.techniques.quant import QuantConfig
from helpers import PROMPT_LEN, VOCAB, make_family_model, make_tiny_model, reference_greedy

DRAFT_LAYERS = 5
CAPACITY = 64

INNERS: dict[str, tuple[TechniqueConfig, ...]] = {
    "none": (),
    "jump": (JumpConfig(target_layer=1, source_layer=2, exit_layer=4),),
    "eagle3": (Eagle3Config(),),
    "early_exit": (EarlyExitConfig(exit_layer=3, adaptation="full"),),
    "int4": (QuantConfig(group_size=None, backend="reference"),),
}
DRAFTING = ("jump", "eagle3", "early_exit")


@pytest.fixture(scope="module")
def draft_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("hier_draft5")
    truncated(make_tiny_model(), DRAFT_LAYERS).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def gemma_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A tiny Gemma-4 with KV sharing (layer 5 reads layer 4, layer 6 reads layer 3), standing in for E2B."""
    path = tmp_path_factory.mktemp("hier_gemma4")
    make_family_model("gemma4_text").save_pretrained(path)
    return str(path)


def _prompts(seed: int = 1, lengths: tuple[int, ...] = (PROMPT_LEN, 7, 20)) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(1, VOCAB, (n,), generator=generator) for n in lengths]


def _model(path: str, inner: object, base: torch.nn.Module | None = None, **decoding) -> economize.EfficientModel:
    config = HierDraftModelConfig(model=path, inner=inner, dtype="float32")
    return economize.apply(base if base is not None else make_tiny_model(), config,
                           decoding=DecodeConfig(**decoding) if decoding else None)


# ---- configuration -------------------------------------------------------------------------------------------------
def test_registration_and_config_round_trip() -> None:
    assert TECHNIQUES.get("draft_model_hier") is HierDraftModelTechnique
    for inner in INNERS.values():
        config = HierDraftModelConfig(model="org/draft", inner=inner)
        assert HierDraftModelConfig.from_dict(config.to_dict()) == config
    by_path = HierDraftModelConfig(model="org/draft", inner="/runs/e2b_jump/final")
    assert by_path.checkpoint == "/runs/e2b_jump/final" and by_path.inner == ()
    assert HierDraftModelConfig.from_dict(by_path.to_dict()) == by_path
    with pytest.raises(ConfigError):
        HierDraftModelConfig(model="org/draft", inner=(DraftModelConfig(model="org/other"),))
    with pytest.raises(ConfigError):
        HierDraftModelConfig(model="org/draft", inner=INNERS["jump"], checkpoint="/runs/x/final")


def test_inner_configs_parse_from_a_string() -> None:
    """The bench string form ``name:k=v;k=v|name2:...`` (a ``tech:`` line cannot nest configs otherwise)."""
    assert parse_inner("jump:target_layer=1;source_layer=2;exit_layer=4") == INNERS["jump"]
    assert parse_inner("quant:group_size=null;backend=\"reference\"") == INNERS["int4"]
    assert parse_inner("eagle3|quant:backend=\"reference\";group_size=null") == (*INNERS["eagle3"], *INNERS["int4"])
    config = HierDraftModelConfig(model="org/draft", inner="early_exit:exit_layer=3;adaptation=\"full\"")
    assert config.inner == INNERS["early_exit"] and not config.checkpoint


def test_inner_events_move_to_the_draft_networks() -> None:
    assert nested_module(None) == "draft_model"
    assert nested_module("draft_model") == "draft_model"
    assert nested_module("eagle3") == "draft_model.eagle3"
    assert nested_module("draft_model.eagle3") == "draft_model.eagle3"


# ---- lossless decoding ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("inner", sorted(INNERS))
@pytest.mark.parametrize("cycle_length", [1, 3, 5])
def test_hierarchical_drafting_equals_plain_greedy(draft_dir: str, inner: str, cycle_length: int) -> None:
    base = make_tiny_model()
    model = _model(draft_dir, INNERS[inner], base, cycle_length=cycle_length)
    prompts, new = _prompts(), [30, 21, 26]
    results = model.decode_batch(prompts, new)
    for prompt, result, n in zip(prompts, results, new):
        assert torch.equal(result.tokens, reference_greedy(base, prompt, n))
    if cycle_length > 1:
        accepted = sum(a for r in results for _, a in r.acceptance)
        assert accepted > 0  # the exact first draft of a truncated draft LM is often right


@pytest.mark.parametrize("inner", ["jump", "eagle3", "early_exit", "int4", "none"])
def test_a_kv_sharing_draft_lm_is_lossless(gemma_dir: str, inner: str) -> None:
    configs = INNERS[inner]
    if inner == "jump":  # m=1, u=2, r=4 ends the window before the KV-sharing layers 5 and 6
        configs = (JumpConfig(target_layer=1, source_layer=2, exit_layer=4),)
    base = make_tiny_model()
    model = _model(gemma_dir, configs, base, cycle_length=4)
    for prompt, result in zip(_prompts(), model.decode_batch(_prompts(), 20)):
        assert torch.equal(result.tokens, reference_greedy(base, prompt, 20))


def test_a_jump_window_over_stale_shared_kv_is_refused(gemma_dir: str) -> None:
    """Layer 6 reads layer 3's cache and layer 5 reads layer 4's: a jump to m >= 3 that runs them never wrote it."""
    gemma = make_family_model("gemma4_text")
    adapter = adapter_for(gemma)
    for m, u, r in ((1, 2, 4), (3, 3, 5), (4, 4, 4)):
        JumpConfig(target_layer=m, source_layer=u, exit_layer=r).validate(adapter)
    for m, u, r in ((3, 4, 6), (4, 5, 6), (4, 4, 5)):
        with pytest.raises(ConfigError, match="KV-sharing"):
            JumpConfig(target_layer=m, source_layer=u, exit_layer=r).validate(adapter)
    with pytest.raises(ConfigError, match="KV-sharing"):
        _model(gemma_dir, (JumpConfig(target_layer=4, source_layer=4, exit_layer=6),))


def test_cost_log_moves_inner_calls_to_the_draft_lm(draft_dir: str) -> None:
    model = _model(draft_dir, INNERS["eagle3"], cycle_length=4)
    result = model.decode(_prompts()[0], 24)
    modules = {e.module for e in result.cost.events if e.kind != "exact"}
    assert modules <= {"draft_model", "draft_model.eagle3"} and "draft_model.eagle3" in modules
    catchups = [e for e in result.cost.events if e.kind == CATCHUP]
    assert (catchups[0].position, catchups[0].tokens) == (0, PROMPT_LEN)
    drafts = [e for e in result.cost.events if e.kind in ("draft", "draft_wasted")]
    assert len(drafts) == sum(k for k, _ in result.acceptance)


# ---- the drafter on its own: exact first draft and rollback -------------------------------------------------------
def _request(seq: torch.Tensor, ends: list[int], budgets: list[int]) -> DraftRequest:
    config = DecodeConfig()
    return DraftRequest(seq, ends, budgets, selector=GreedySelector(), verifier=GreedyVerifier(config),
                        policy=FixedLength(config), costs=[CostLog() for _ in ends], layer_span=(1, 1))


@torch.no_grad()
def _greedy(model: torch.nn.Module, prefix: torch.Tensor) -> int:
    return int(model(prefix.view(1, -1)).logits[0, -1].argmax())


def _drafter(accelerated: economize.EfficientModel) -> HierDraftModelDrafter:
    technique = accelerated.drafting_technique
    drafter = HierDraftModelDrafter(accelerated.runner, VOCAB, lambda: technique.drafter(accelerated.runner))
    drafter.begin(None, SimpleNamespace(capacity=CAPACITY), 2)
    return drafter


@pytest.mark.parametrize("inner", DRAFTING)
@torch.no_grad()
def test_the_first_draft_is_exact_and_a_rejection_rolls_back(inner: str) -> None:
    """The first draft of every cycle is the plain draft LM's greedy token. After a rejection the drafter proposes
    exactly what a fresh drafter proposes on the committed tokens: nothing of the rejected drafts survives."""
    draft_lm = truncated(make_tiny_model(), DRAFT_LAYERS)
    accelerated = economize.apply(draft_lm, *INNERS[inner])
    drafter = _drafter(accelerated)
    generator = torch.Generator().manual_seed(0)
    seq = torch.zeros(2, CAPACITY + 1, dtype=torch.long)
    seq[:, :24] = torch.randint(1, VOCAB, (2, 24), generator=generator)
    ends = [9, 12]

    first = drafter.propose(_request(seq, ends, [4, 4]))
    for b in range(2):
        assert int(first.tokens[b, 0]) == _greedy(draft_lm, seq[b, :ends[b]])
    # row 0 accepts two drafts and the correction; row 1 rejects the first draft
    seq[0, ends[0]:ends[0] + 2] = first.tokens[0, :2]
    seq[0, ends[0] + 2] = (first.tokens[0, 2] + 1) % VOCAB
    seq[1, ends[1]] = (first.tokens[1, 0] + 1) % VOCAB
    ends = [ends[0] + 3, ends[1] + 1]

    second = drafter.propose(_request(seq, ends, [4, 4]))
    fresh = _drafter(accelerated).propose(_request(seq, ends, [4, 4]))
    for b in range(2):
        assert int(second.tokens[b, 0]) == _greedy(draft_lm, seq[b, :ends[b]])
    assert torch.equal(second.tokens, fresh.tokens)


# ---- save and load -------------------------------------------------------------------------------------------------
def test_inner_drafter_loads_from_an_economize_checkpoint(draft_dir: str, tmp_path: Path) -> None:
    """A drafter trained on the draft LM (saved with economize.save) is named by its checkpoint directory."""
    draft_lm = truncated(make_tiny_model(), DRAFT_LAYERS)
    trained = economize.apply(draft_lm, *INNERS["jump"])
    with torch.no_grad():
        for parameter in trained.techniques["jump"].parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
    economize.save(trained, tmp_path / "inner")
    base = make_tiny_model()
    model = _model(draft_dir, str(tmp_path / "inner"), base, cycle_length=4)
    loaded = model.drafting_technique.inner_model.techniques["jump"]
    assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(),
                                                 trained.techniques["jump"].state_dict().values()))
    prompt = _prompts()[0]
    assert torch.equal(model.decode(prompt, 20).tokens, reference_greedy(base, prompt, 20))

    economize.save(model, tmp_path / "outer")
    again = economize.load(make_tiny_model(), tmp_path / "outer")
    assert again.drafting_technique.config == model.drafting_technique.config
    first, second = model.decode(prompt, 20), again.decode(prompt, 20)
    assert torch.equal(first.tokens, second.tokens) and first.acceptance == second.acceptance

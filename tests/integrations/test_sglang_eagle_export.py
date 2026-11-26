"""The ``"sglang/eagle"`` exporter and the SGLang adapter of ``eagle``, checked on CPU (SGLang is not installed).

The folder is the one SGLang's ``LlamaForCausalLMEagle`` (``sglang/srt/models/llama_eagle.py``) loads: the vLLM
folder with SGLang's architecture name and an ``fc.bias`` always (SGLang's ``fc`` is biased). The path has not run
on SGLang, so :func:`economize.backend_support` reports it as untested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

import economize
from economize.backends import UnsupportedBackendError, export_drafter, exporter_for
from economize.backends.sglang.export import EAGLE_ARCHITECTURE, EagleSglangExporter
from economize.backends.sglang.serving import check_servable, to_sglang
from economize.backends.vllm.eagle.export import CONFIG_KEY
from economize.techniques.eagle import EagleConfig
from economize.techniques.eagle.formats import state_from_eagle
from helpers import make_tiny_model, perturb


def _model(**options: Any) -> Any:
    model = economize.apply(make_tiny_model(seed=0), EagleConfig(**options))
    perturb(model.techniques["eagle"], 0.05, seed=1)
    return model


def test_the_registered_exporter_is_picked() -> None:
    assert isinstance(exporter_for(_model(), "sglang"), EagleSglangExporter)


@pytest.mark.parametrize("fc_bias", [True, False])
def test_config_names_sglangs_eagle_model(fc_bias: bool, tmp_path: Path) -> None:
    model = _model(fc_bias=fc_bias)
    sglang = json.loads((export_drafter(model, tmp_path / "s", backend="sglang") / "config.json").read_text())
    vllm = json.loads((export_drafter(model, tmp_path / "v", backend="vllm") / "config.json").read_text())
    assert sglang["architectures"] == [EAGLE_ARCHITECTURE] and sglang["model_type"] == "llama"
    # SGLang reads "bias" as the attention bias too, and needs no economize block
    assert CONFIG_KEY not in sglang and "bias" not in sglang
    assert {k: v for k, v in sglang.items() if k != "architectures"} == {
        k: v for k, v in vllm.items() if k not in ("architectures", CONFIG_KEY)}


@pytest.mark.parametrize("fc_bias", [True, False])
def test_fc_bias_is_always_written(fc_bias: bool, tmp_path: Path) -> None:
    model = _model(fc_bias=fc_bias)
    sglang = load_file(str(export_drafter(model, tmp_path / "s", backend="sglang") / "model.safetensors"))
    vllm = load_file(str(export_drafter(model, tmp_path / "v", backend="vllm") / "model.safetensors"))
    assert set(sglang) == set(vllm) | {"fc.bias"}
    for name, tensor in vllm.items():
        assert torch.equal(sglang[name], tensor), name
    fc = model.techniques["eagle"].layer.fc
    want = fc.bias.detach() if fc_bias else torch.zeros(fc.out_features, dtype=fc.weight.dtype)
    assert torch.equal(sglang["fc.bias"], want.to(sglang["fc.bias"].device))
    # biased attention: SGLang's Llama attention puts the bias on o_proj too, the drafter's is zero
    o_bias = sglang["layers.0.self_attn.o_proj.bias"]
    assert torch.equal(o_bias, torch.zeros_like(o_bias))


def test_round_trip_through_the_official_reader(tmp_path: Path) -> None:
    model = _model()
    technique = model.techniques["eagle"]
    folder = export_drafter(model, tmp_path / "s", backend="sglang")
    state = state_from_eagle(load_file(str(folder / "model.safetensors")))
    for name, tensor in technique.state_dict().items():
        if not name.startswith("rotary."):
            assert torch.equal(state[name].to(tensor.device), tensor), name


@pytest.fixture
def tiny_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny"
    make_tiny_model(seed=0).save_pretrained(folder)
    return folder


def _base(folder: Path) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32)


@pytest.mark.parametrize("fc_bias", [True, False])
def test_the_plan_serves_algorithm_eagle(fc_bias: bool, tiny_dir: Path, tmp_path: Path) -> None:
    model = economize.apply(_base(tiny_dir), EagleConfig(fc_bias=fc_bias))
    perturb(model.techniques["eagle"], 0.02, seed=1)
    plan = to_sglang(model, tmp_path / "out", num_speculative_tokens=3)
    args = plan.server_args
    assert args["speculative_algorithm"] == "EAGLE" and plan.techniques == {"eagle": "native"}
    assert (args["speculative_num_steps"], args["speculative_eagle_topk"], args["speculative_num_draft_tokens"]) == (
        3, 1, 4)
    folder = Path(args["speculative_draft_model_path"])
    assert folder == tmp_path / "out" / "drafter" and (folder / "model.safetensors").is_file()
    assert json.loads((folder / "config.json").read_text())["architectures"] == [EAGLE_ARCHITECTURE]


def test_backend_support_reports_sglang_as_untested() -> None:
    support = economize.backend_support(EagleConfig())
    assert support["sglang"].status.value == "untested"
    assert "has not run SGLang" in support["sglang"].detail
    assert support["vllm"].status.value == "real"


def test_zero_source_first_is_refused(tiny_dir: Path) -> None:
    model = economize.apply(_base(tiny_dir), EagleConfig(zero_source_first=True))
    with pytest.raises(UnsupportedBackendError, match="zero_source_first"):
        check_servable(model)

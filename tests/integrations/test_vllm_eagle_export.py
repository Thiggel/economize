"""The ``"vllm/eagle"`` exporter and the vLLM adapter of ``eagle``, checked on CPU: the folder is the layout of the
published EAGLE-1 heads that vLLM's ``method="eagle"`` loads, reading it back with economize's EAGLE reader gives the
exported drafter, and the serving plan names the method and the architecture of the head."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

import economize
from economize.backends import UnsupportedBackendError, export_drafter, exporter_for
from economize.backends.vllm.eagle.export import BIASED_ARCHITECTURE, CONFIG_KEY, EagleVllmExporter
from economize.backends.vllm.serving import check_servable, to_vllm
from economize.techniques.eagle import EagleConfig
from economize.techniques.eagle.formats import state_from_eagle
from helpers import VOCAB, make_tiny_model, perturb


def _model(**options: Any) -> Any:
    model = economize.apply(make_tiny_model(seed=0), EagleConfig(**options))
    perturb(model.techniques["eagle"], 0.05, seed=1)
    return model


def test_the_registered_exporter_is_picked() -> None:
    assert isinstance(exporter_for(_model(), "vllm"), EagleVllmExporter)


@pytest.mark.parametrize("fc_bias", [True, False])
def test_official_tensor_names(fc_bias: bool, tmp_path: Path) -> None:
    model = _model(fc_bias=fc_bias)
    folder = export_drafter(model, tmp_path / "eagle", backend="vllm")
    tensors = load_file(str(folder / "model.safetensors"))
    state = model.techniques["eagle"].state_dict()
    layer = {name.removeprefix("layer.") for name in state if name.startswith("layer.")}
    want = {name if name.startswith("fc.") else "layers.0." + name for name in layer if not name.startswith("rotary")}
    want |= {"layers.0.self_attn.o_proj.bias"} if "self_attn.q_proj.bias" in layer else set()
    assert set(tensors) == want
    assert ("fc.bias" in tensors) is fc_bias
    assert not any(name.startswith(("embed_tokens", "lm_head", "norm", "model.")) for name in tensors)
    assert not any("input_layernorm" in name for name in tensors)  # EAGLE-1's draft layer has no input norm


@pytest.mark.parametrize("bias", [True, False])
def test_o_proj_bias_is_zero_when_vllm_allocates_one(bias: bool, tmp_path: Path) -> None:
    folder = export_drafter(_model(attention_bias=bias), tmp_path / "eagle", backend="vllm")
    tensors = load_file(str(folder / "model.safetensors"))
    config = json.loads((folder / "config.json").read_text())
    assert config["attention_bias"] is bias and "bias" not in config
    if bias:
        assert torch.equal(tensors["layers.0.self_attn.o_proj.bias"], torch.zeros(64, dtype=tensors["fc.weight"].dtype))
    else:
        assert "layers.0.self_attn.o_proj.bias" not in tensors


@pytest.mark.parametrize(("fc_bias", "architecture"), [(True, BIASED_ARCHITECTURE), (False, "LlamaForCausalLM")])
def test_config_is_a_one_layer_llama(fc_bias: bool, architecture: str, tmp_path: Path) -> None:
    model = _model(fc_bias=fc_bias)
    config = json.loads((export_drafter(model, tmp_path / "eagle", backend="vllm") / "config.json").read_text())
    assert config["architectures"] == [architecture] and config["model_type"] == "llama"
    assert config["num_hidden_layers"] == 1 and config["hidden_size"] == 64 and config["vocab_size"] == VOCAB
    assert (config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]) == (4, 2, 16)
    assert config["rope_parameters"]["rope_theta"] == model.config.rope_parameters["rope_theta"]
    assert (CONFIG_KEY in config) is fc_bias
    # vLLM's EAGLEConfig prefixes "Eagle" unless the name starts with it: the biased name must stay economize's
    assert BIASED_ARCHITECTURE.startswith("Eagle")


def test_round_trip_through_the_official_reader(tmp_path: Path) -> None:
    model = _model()
    technique = model.techniques["eagle"]
    folder = export_drafter(model, tmp_path / "eagle", backend="vllm")
    state = state_from_eagle(load_file(str(folder / "model.safetensors")))
    original = {name: tensor for name, tensor in technique.state_dict().items() if not name.startswith("rotary.")}
    assert set(state) == set(original)
    for name, tensor in original.items():
        assert torch.equal(state[name].to(tensor.device), tensor), name


@pytest.fixture
def tiny_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "tiny"
    make_tiny_model(seed=0).save_pretrained(folder)
    return folder


def _base(folder: Path) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32)


@pytest.mark.parametrize(("fc_bias", "level"), [(True, "plugin"), (False, "native")])
def test_the_plan_serves_method_eagle(fc_bias: bool, level: str, tiny_dir: Path, tmp_path: Path) -> None:
    model = economize.apply(_base(tiny_dir), EagleConfig(fc_bias=fc_bias))
    perturb(model.techniques["eagle"], 0.02, seed=1)
    plan = to_vllm(model, tmp_path / "out", num_speculative_tokens=3)
    assert plan.speculative is not None and plan.speculative["method"] == "eagle"
    assert plan.speculative["model"] == str(tmp_path / "out" / "drafter")
    assert plan.techniques == {"eagle": level}
    assert economize.backend_support(EagleConfig(fc_bias=fc_bias))["vllm"].status.value == "real"


def test_zero_source_first_is_refused(tiny_dir: Path) -> None:
    model = economize.apply(_base(tiny_dir), EagleConfig(zero_source_first=True))
    with pytest.raises(UnsupportedBackendError, match="zero_source_first"):
        check_servable(model)

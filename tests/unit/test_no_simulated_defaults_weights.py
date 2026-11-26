"""Weight compression has no simulated default: with its default configuration, every weight technique runs on a
real kernel or is refused with a reason, on every backend (:func:`economize.backend_support`).

Configurations that would keep dense stand-ins (dequantized weights, masked dense weights, densified exports) are
refused. The dense references the tests compare kernels against live in ``tests/references.py`` only
(``quant(backend="reference")``, :class:`MaskedPruneConfig`): they are reported as simulated on ``transformers``
and refused by every runtime.
"""

from __future__ import annotations

import pytest
import torch

import economize
from economize import SupportStatus
from economize.errors import ConfigError, UnregisteredNameError
from economize.techniques.draft_prune import DraftPruneConfig
from economize.techniques.prune import SEMI_STRUCTURED_KERNELS, PruneConfig
from economize.techniques.quant import DraftQuantConfig, QuantConfig
from economize.techniques.quant.backends import QUANT_BACKENDS
from helpers import make_tiny_model
from references import MaskedPruneConfig

#: The weight-compression techniques and the backends on which their default configuration runs a real kernel.
REAL_DEFAULTS: dict[str, set[str]] = {
    "quant": {"transformers", "vllm", "sglang", "onnx", "gguf"},  # mlx: untested, economize never ran MLX
    "draft_quant": {"transformers"},
    "draft_prune": {"transformers"},
    "prune": {"transformers"},
    "lowrank": {"transformers", "vllm", "onnx"},
    "littlebit": {"transformers"},
    "depth_prune": {"transformers", "vllm", "sglang", "onnx", "gguf"},  # mlx, trtllm: untested
}
BACKENDS = {"transformers", "vllm", "sglang", "onnx", "gguf", "mlx", "trtllm"}


def test_every_backend_is_reported() -> None:
    assert set(economize.backend_support("quant")) >= BACKENDS


@pytest.mark.parametrize("name", sorted(REAL_DEFAULTS))
def test_no_default_is_simulated(name: str) -> None:
    for backend, support in economize.backend_support(name).items():
        assert support.status is not SupportStatus.SIMULATED, (name, backend, support.detail)
        assert support.simulation is None, (name, backend)
        if support.status is SupportStatus.UNSUPPORTED:
            assert len(support.detail) > 20, (name, backend, support.detail)  # an honest reason, not a blank


def _no_kernel_installed(name: str) -> bool:
    """Whether backend="auto" found no installed kernel for the default of ``name`` (CI installs none)."""
    support = economize.backend_support(name)["transformers"]
    return support.status is SupportStatus.UNSUPPORTED and "found no real kernel" in support.detail


@pytest.mark.parametrize("name", sorted(REAL_DEFAULTS))
def test_real_defaults_are_the_documented_ones(name: str) -> None:
    real = {backend for backend, support in economize.backend_support(name).items()
            if support.status is SupportStatus.REAL}
    expected = REAL_DEFAULTS[name] - ({"transformers"} if _no_kernel_installed(name) else set())
    assert real & BACKENDS == expected


@pytest.mark.parametrize(
    ("backend", "words"),
    [
        ("vllm", "2:4 GEMM"),
        ("sglang", "2:4 scheme"),
        ("onnx", "2:4 sparse kernel"),
        ("trtllm", "weight_sparsity"),
    ],
)
def test_prune_refusals_name_the_missing_kernel(backend: str, words: str) -> None:
    support = economize.backend_support("prune")[backend]
    assert support.status is SupportStatus.UNSUPPORTED
    assert words in support.detail and "dense cost" in support.detail
    assert "semi_structured=False" not in support.detail  # no user option keeps masked dense weights


@pytest.mark.parametrize("name", ["draft_quant", "draft_prune"])
def test_draft_compression_refusals_say_why(name: str) -> None:
    support = economize.backend_support(name)
    for backend in ("vllm", "sglang"):
        assert support[backend].status is SupportStatus.UNSUPPORTED, (name, backend)
        assert "draft" in support[backend].detail


def test_no_dequantized_backend_is_registered() -> None:
    """``"fake"`` (dequantized weights) is gone; the dequantized reference exists only in the test suite."""
    assert "fake" not in QUANT_BACKENDS
    with pytest.raises(UnregisteredNameError, match="fake"):
        QuantConfig(backend="fake")
    with pytest.raises(UnregisteredNameError, match="fake"):
        DraftQuantConfig(backend="fake")


def test_no_dense_semi_structured_kernel_is_registered() -> None:
    assert "dense" not in SEMI_STRUCTURED_KERNELS
    with pytest.raises(ConfigError):
        PruneConfig(sparsity="2:4", semi_structured_kernel="dense")


@pytest.mark.parametrize(
    ("config_type", "kwargs"),
    [
        (PruneConfig, {"semi_structured": False}),
        (PruneConfig, {"sparsity": 0.5}),
        (PruneConfig, {"sparsity": "4:8"}),
        (PruneConfig, {"sparsity": "1:4"}),
        (DraftPruneConfig, {"semi_structured": False}),
        (DraftPruneConfig, {"n": 4, "m": 8}),
        (DraftPruneConfig, {"n": 1, "m": 4}),
    ],
)
def test_masked_dense_pruning_is_not_a_user_option(config_type: type, kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigError, match="2:4"):
        config_type(**kwargs)


# ---- the explicit references ---------------------------------------------------------------------------------------
REFERENCES = [
    ("quant", QuantConfig(backend="reference")),
    ("prune", MaskedPruneConfig(semi_structured=False)),
    ("prune", MaskedPruneConfig(sparsity=0.5)),
]


@pytest.mark.parametrize(("name", "config"), REFERENCES)
def test_explicit_references_still_report_simulated(name: str, config: object) -> None:
    support = economize.backend_support(config)["transformers"]  # type: ignore[arg-type]
    assert support.status is SupportStatus.SIMULATED and support.simulation is not None, name
    assert "saves no" in support.detail


@pytest.mark.parametrize("backend", ["vllm", "sglang", "onnx", "gguf", "mlx", "trtllm"])
@pytest.mark.parametrize(
    "config", [MaskedPruneConfig(semi_structured=False), QuantConfig(backend="reference")], ids=["prune", "quant"]
)
def test_no_runtime_writes_the_dense_references(backend: str, config: object) -> None:
    """A runtime export of a dense reference would serve the dense model: every runtime refuses it."""
    support = economize.backend_support(config)[backend]  # type: ignore[arg-type]
    assert support.status is SupportStatus.UNSUPPORTED, (backend, support.detail)
    assert support.simulation is None


def test_draft_quant_reference_is_simulated() -> None:
    support = economize.backend_support(DraftQuantConfig(backend="reference"))["transformers"]
    assert support.status is SupportStatus.SIMULATED


# ---- configurations without a real kernel are refused, not simulated ------------------------------------------------
@pytest.mark.parametrize("sparsity", [0.5, "4:8"])
def test_patterns_without_a_sparse_kernel_are_refused(sparsity: float | str) -> None:
    with pytest.raises(ConfigError, match="only 2:4 pruning has a sparse kernel") as caught:
        PruneConfig(sparsity=sparsity)
    assert "semi_structured=False" not in str(caught.value)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU refusal")
def test_default_prune_on_cpu_asks_for_a_gpu_before_any_weight_changes() -> None:
    model = make_tiny_model(num_layers=2)
    before = {name: weight.clone() for name, weight in model.state_dict().items()}
    with pytest.raises(ConfigError, match=r"compute capability >= 8\.0") as caught:
        economize.apply(model, PruneConfig(method="magnitude"))
    assert "semi_structured=False" not in str(caught.value)
    assert all(torch.equal(before[name], weight) for name, weight in model.state_dict().items())


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU refusal")
def test_default_quant_on_cpu_lists_the_extras_to_install() -> None:
    with pytest.raises(ConfigError, match=r"backend='auto' found no real kernel") as caught:
        economize.apply(make_tiny_model(num_layers=2), QuantConfig())
    message = str(caught.value)
    assert "economize[" in message and "reference" not in message and "fake" not in message


def test_auto_refuses_a_layout_no_kernel_stores() -> None:
    with pytest.raises(ConfigError, match=r"no real kernel that stores format 'int3'") as caught:
        QuantConfig(format="int3")
    assert "fake" not in str(caught.value) and "reference" not in str(caught.value)


def test_export_only_weights_run_in_calibration_passes_only() -> None:
    """The compressed-tensors backend refuses inference in PyTorch, but techniques stacked on it calibrate."""
    pytest.importorskip("compressed_tensors")
    from economize.techniques.kv_quant.fp8 import FP8KVConfig

    ids = torch.arange(1, 20)[None]
    model = economize.apply(make_tiny_model(num_layers=2),
                            QuantConfig(format="int4", group_size=32, backend="compressed-tensors"),
                            FP8KVConfig(scale="tensor"), calibration=[ids])
    with pytest.raises(ConfigError, match="export-only"), torch.no_grad():
        model(ids)

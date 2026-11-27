"""Technique declarations (:class:`economize.TechniqueInfo`), the compatibility queries built on them, and the
simulated-path report per backend (:func:`economize.backend_support`)."""

from __future__ import annotations

import importlib.util

import pytest

import economize
from economize import (
    TECHNIQUES,
    Family,
    IncompatibleTechniquesError,
    Saving,
    SimulatedPathWarning,
    SupportStatus,
    TechniqueConfig,
    TechniqueInfo,
    WeightStorage,
)
from economize.backends.sglang.serving.base import SGLANG_TECHNIQUES
from economize.backends.sglang.serving.weights import DelegatedSglang
from economize.core.metadata import saving_names
from economize.errors import ConfigError, UnregisteredNameError
from economize.techniques.jump import JumpConfig
from economize.techniques.kv_evict import KVEvictConfig
from economize.techniques.kv_quant import KIVIConfig
from economize.techniques.mlp_sparsity import CatsConfig, DejaVuConfig
from economize.techniques.prune import PruneConfig
from economize.techniques.quant import DraftQuantConfig, QuantConfig
from economize.techniques.sparsity import TealConfig
from helpers import make_tiny_model
from references import MaskedPruneConfig

JUMP = JumpConfig(target_layer=2, source_layer=4)


def test_every_technique_declares_its_info() -> None:
    for name in TECHNIQUES.names():
        technique = TECHNIQUES.get(name)
        assert isinstance(technique.info, TechniqueInfo), name
        assert technique.lossless is technique.info.lossless, name
        assert technique.info.saves != Saving.NONE or technique.info.requires, name  # an enabler may save nothing


def test_matrix_is_symmetric_and_covers_every_listed_technique() -> None:
    matrix = economize.compatibility_matrix()
    assert list(matrix) == economize.listed_techniques()
    for a, row in matrix.items():
        assert row[a] == f"technique {a!r} is applied twice"
        for b, reason in row.items():
            assert (reason is None) == (matrix[b][a] is None), (a, b)


@pytest.mark.parametrize(
    ("a", "b", "reason"),
    [
        ("jump", "eagle3", "draft"),
        ("calm", "mod", "dynamic-depth"),
        ("kivi", "kv_fp8", "quantize"),
        ("kv_evict", "kv_evict_fused", "evict"),
    ],
)
def test_one_technique_per_exclusive_family(a: str, b: str, reason: str) -> None:
    assert not economize.compatible(a, b)
    assert reason in str(economize.incompatibility(a, b))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (TealConfig(), "kivi"),
        (MaskedPruneConfig(semi_structured=False), "quant"),
        ("jump", "kivi"),
        ("eagle3", "teal"),
    ],
)
def test_orthogonal_techniques_combine(a: object, b: str) -> None:
    assert economize.compatible(a, b)  # type: ignore[arg-type]


def test_queries_accept_names_classes_configs_and_techniques() -> None:
    model = economize.apply(make_tiny_model(), JUMP)
    for ref in ("jump", TECHNIQUES.get("jump"), JUMP, model.techniques["jump"]):
        assert not economize.compatible(ref, "eagle3")
        assert economize.compatible(ref, "teal")


def test_a_configuration_is_checked_as_configured() -> None:
    """2:4 storage as sparse tensors leaves nothing a later weight transform can rewrite; the masked-dense test
    reference does.

    Every user ``PruneConfig`` stores 2:4 sparse tensors, so it is refused next to quantization by name too."""
    assert economize.compatible(MaskedPruneConfig(semi_structured=False), QuantConfig())
    assert economize.compatible(MaskedPruneConfig(sparsity=0.5), QuantConfig())  # unstructured: masked weights
    assert not economize.compatible(PruneConfig(), QuantConfig()) and not economize.compatible("prune", "quant")
    sparse = PruneConfig(sparsity="2:4", semi_structured=True)
    reason = str(economize.incompatibility(sparse, QuantConfig()))
    assert "cannot transform" in reason and "semi_structured=False" not in reason
    assert economize.incompatibility(QuantConfig(), sparse) == economize.incompatibility(sparse, QuantConfig())


# ---- weight storage ------------------------------------------------------------------------------------------------
SPARSE_ACTIVATION_KERNELS = [
    TealConfig(),
    TealConfig(backend="triton"),
    TealConfig(backend="triton_autotune"),
    CatsConfig(),
    CatsConfig(backend="triton"),
    DejaVuConfig(),
]
PACKED_WEIGHTS = [
    QuantConfig(),
    QuantConfig(backend="torchao"),
    QuantConfig(backend="marlin"),
    PruneConfig(),
    PruneConfig(semi_structured_kernel="cutlass"),
]
DENSE_WEIGHTS = [
    QuantConfig(backend="reference"),
    QuantConfig(format="int8", backend="compressed-tensors"),
    MaskedPruneConfig(semi_structured=False),
    MaskedPruneConfig(sparsity=0.5),
]


@pytest.mark.parametrize("sparse", SPARSE_ACTIVATION_KERNELS, ids=lambda c: f"{c.technique}-{c.backend}")
@pytest.mark.parametrize("weights", PACKED_WEIGHTS, ids=["quant-auto", "torchao", "marlin", "prune-2:4", "cutlass"])
def test_sparse_activation_kernels_refuse_packed_weights(sparse: TechniqueConfig, weights: TechniqueConfig) -> None:
    """TEAL's GEMV and the row-masked MLP GEMV read dense 16-bit weights; no kernel reads packed quantized or 2:4
    sparse ones, so the pair is refused in both orders with the reason; the techniques have no other path."""
    reason = economize.incompatibility(sparse, weights)
    assert reason is not None and reason == economize.incompatibility(weights, sparse)
    assert "reads dense floating-point weights" in reason and "only on" in reason and "backend='dense'" not in reason
    assert ("packed low-bit" if isinstance(weights, QuantConfig) else "2:4 semi-structured") in reason


@pytest.mark.parametrize("sparse", SPARSE_ACTIVATION_KERNELS, ids=lambda c: f"{c.technique}-{c.backend}")
@pytest.mark.parametrize(
    "weights", DENSE_WEIGHTS, ids=["reference", "compressed-tensors", "masked", "unstructured"]
)
def test_sparse_activation_kernels_read_dense_weights(sparse: TechniqueConfig, weights: TechniqueConfig) -> None:
    assert economize.compatible(sparse, weights)


def test_draft_only_quantization_leaves_the_base_weights_dense() -> None:
    assert economize.compatible("teal", "draft_quant") and economize.compatible("cats", DraftQuantConfig())
    assert TECHNIQUES.get("draft_quant").weight_storage_for(DraftQuantConfig()) is None


def test_weight_storage_is_declared_by_the_kernels() -> None:
    quant, prune = (TECHNIQUES.get(name) for name in ("quant", "prune"))
    assert quant.weight_storage_for(QuantConfig()) is WeightStorage.QUANTIZED
    assert quant.weight_storage_for(QuantConfig(backend="reference")) is WeightStorage.DENSE
    assert prune.weight_storage_for(PruneConfig()) is WeightStorage.SEMI_STRUCTURED
    assert prune.weight_storage_for(MaskedPruneConfig(semi_structured=False)) is WeightStorage.DENSE
    for config in SPARSE_ACTIVATION_KERNELS:  # every user backend runs a kernel over dense 16-bit weights
        access = TECHNIQUES.get(config.technique).weight_access_for(config)
        assert access is not None and access.storages == frozenset({WeightStorage.DENSE}), config


def test_a_recipe_refuses_sparse_activation_kernels_on_packed_weights() -> None:
    with pytest.raises(IncompatibleTechniquesError, match="TEAL's sparse Triton GEMV"):
        economize.apply(make_tiny_model(), PruneConfig(), TealConfig())


def test_recipes_apply_the_same_rules() -> None:
    reason = economize.incompatibility("kivi", "kv_fp8")
    with pytest.raises(IncompatibleTechniquesError, match="quantize"):
        economize.apply(make_tiny_model(), KIVIConfig(), economize.TECHNIQUES.get("kv_fp8").config_class())
    assert reason is not None


def test_a_required_family_is_checked_on_the_whole_recipe() -> None:
    """``draft_quant`` quantizes a drafter; the pair query accepts it, a recipe without a drafter does not."""
    assert TECHNIQUES.get("draft_quant").info.requires == (Family.DRAFTING,)
    with pytest.raises(IncompatibleTechniquesError, match="draft"):
        economize.apply(make_tiny_model(), DraftQuantConfig())


# ---- simulated paths -----------------------------------------------------------------------------------------------
def _status(name: object, backend: str) -> SupportStatus:
    return economize.backend_support(name)[backend].status  # type: ignore[arg-type]


def test_backends_are_reported() -> None:
    assert {"transformers", "vllm", "sglang"} <= set(economize.backend_support("jump"))


SIMULATED_REFERENCES = [
    TealConfig(backend="reference"), MaskedPruneConfig(semi_structured=False), QuantConfig(backend="reference"),
]


@pytest.mark.parametrize("name", SIMULATED_REFERENCES, ids=["teal-reference", "prune-masked", "quant-reference"])
def test_simulated_hugging_face_paths_are_reported(name: object) -> None:
    support = economize.backend_support(name)["transformers"]  # type: ignore[arg-type]
    assert support.status is SupportStatus.SIMULATED
    assert support.simulation is not None and "saves no" in support.detail


@pytest.mark.parametrize("config", SPARSE_ACTIVATION_KERNELS, ids=lambda c: f"{c.technique}-{c.backend}")
def test_activation_sparsity_runs_only_on_its_kernels(config: TechniqueConfig) -> None:
    """TEAL, CATS and Deja Vu have no masked dense backend: every configuration a user can select runs a kernel
    that skips the dropped channels, and ``"dense"`` is refused by name."""
    assert economize.backend_support(config)["transformers"].status is SupportStatus.REAL
    for cls in (TealConfig, CatsConfig, DejaVuConfig):
        with pytest.raises(UnregisteredNameError, match="'dense'"):
            cls(backend="dense")


def test_simulation_names_only_declared_savings() -> None:
    for name in TECHNIQUES.names():
        for backend, support in economize.backend_support(name).items():
            if support.simulation is not None:
                saves = TECHNIQUES.get(name).info.saves
                assert support.simulation.savings & ~saves == Saving.NONE, (name, backend)


def test_the_kernel_decides_whether_a_path_is_simulated() -> None:
    auto = economize.backend_support(QuantConfig())["transformers"]  # backend="auto": the best installed kernel
    assert auto.status is SupportStatus.REAL or "found no real kernel" in auto.detail
    if importlib.util.find_spec("torchao") is not None:
        assert _status(QuantConfig(backend="torchao"), "transformers") is SupportStatus.REAL
    assert _status(QuantConfig(backend="reference"), "transformers") is SupportStatus.SIMULATED  # the reference
    assert _status(PruneConfig(), "transformers") is SupportStatus.REAL  # 2:4 sparse tensors
    assert _status(MaskedPruneConfig(semi_structured=False), "transformers") is SupportStatus.SIMULATED  # masked dense
    with pytest.raises(ConfigError, match="only 2:4 pruning has a sparse kernel"):
        PruneConfig(sparsity=0.5)  # no unstructured kernel: refused when the config is built
    assert _status("kv_evict", "transformers") is SupportStatus.REAL  # streaming in compact storage
    assert _status(KVEvictConfig(method="h2o", heavy=4), "transformers") is SupportStatus.REAL  # compact pools
    assert _status("kv_evict_fused", "transformers") is SupportStatus.REAL  # compact pools
    assert _status("duo_attention", "transformers") is SupportStatus.REAL  # per-head storage
    assert _status("kivi", "transformers") is SupportStatus.REAL  # packed codes


@pytest.mark.parametrize(
    ("config", "storage"), [(KIVIConfig, "simulated"), (KVEvictConfig, "masked")], ids=["kivi", "kv_evict"]
)
def test_the_kv_caches_have_no_simulated_storage(config: type, storage: str) -> None:
    with pytest.raises(economize.ConfigError, match="storage must be one of"):
        config(storage=storage)


def test_serving_backends_report_dense_and_missing_paths() -> None:
    assert _status("kivi", "vllm") is SupportStatus.REAL  # packed pages, full-precision residual in a ring
    assert _status("prune", "vllm") is SupportStatus.UNSUPPORTED  # no 2:4 GEMM in the engine
    # the masked-dense test reference is never served dense
    assert _status(MaskedPruneConfig(semi_structured=False), "vllm") is SupportStatus.UNSUPPORTED
    assert _status("jump", "vllm") is SupportStatus.REAL
    assert _status("calm", "vllm") is SupportStatus.UNSUPPORTED
    assert _status("quant", "sglang") is SupportStatus.REAL
    # the dequantized test reference is never served dense
    assert _status(QuantConfig(backend="reference"), "sglang") is SupportStatus.UNSUPPORTED
    assert _status("prune", "sglang") is SupportStatus.UNSUPPORTED


def test_sglang_reports_the_simulation_of_the_vllm_checkpoint_it_loads() -> None:
    economize.backend_support("prune")  # loads the SGLang adapters
    for name in SGLANG_TECHNIQUES.names():
        adapter = SGLANG_TECHNIQUES.get(name)
        if issubclass(adapter, DelegatedSglang):
            assert adapter.simulation is adapter.vllm.simulation, name


def test_attaching_a_simulated_path_warns() -> None:
    with pytest.warns(SimulatedPathWarning, match="quant runs on a simulated path") as caught:
        model = economize.apply(make_tiny_model(), QuantConfig(group_size=32, backend="reference"))
    assert set(model.simulations()) == {"quant"}
    # the warning names only the savings the path loses (a KV-eviction path still decodes at the technique's speed)
    message = str(caught[0].message)
    assert f"saves no {saving_names(model.simulations()['quant'].savings)}" in message
    assert "speed" not in message


def test_a_real_path_attaches_silently(recwarn: pytest.WarningsRecorder) -> None:
    model = economize.apply(make_tiny_model(), JUMP)
    assert not [w for w in recwarn if issubclass(w.category, SimulatedPathWarning)]
    assert model.simulations() == {}


def test_draft_quantization_needs_drafter_modules() -> None:
    """Retrieval drafters and separate draft LMs own no modules for ``draft_quant``; FREE owns one only with a
    readout head, so that rule is decided by the configuration."""
    from economize.techniques.dynamic_depth.free import FreeConfig

    assert economize.compatible("draft_quant", "eagle3")
    for drafter in ("lookup", "layer_skip", "draft_model"):
        assert "no drafter modules" in str(economize.incompatibility("draft_quant", drafter))
    assert economize.compatible("draft_quant", "free")
    assert not economize.compatible(DraftQuantConfig(), FreeConfig(exit_layer=3))
    assert economize.compatible(DraftQuantConfig(), FreeConfig(exit_layer=3, head="readout"))

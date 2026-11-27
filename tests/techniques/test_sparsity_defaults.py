"""The backends of TEAL, CATS and Deja Vu: the reported support, the refusal of maps the kernels cannot serve by every
backend a user can select, and (on a GPU) that the default ``"auto"`` runs the sparse kernels with tuned launch
parameters and matches the masked dense reference of the tests (:mod:`reference_backends`)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import economize
from economize import SupportStatus
from economize.errors import ConfigError
from economize.techniques.mlp_sparsity import (
    MLP_SPARSITY_BACKENDS,
    AutoMlpBackend,
    CatsConfig,
    DejaVuConfig,
    GatedMlp,
    KernelPlan,
    RowGemvConfig,
    RowTuner,
    TritonMlpBackend,
    TritonOps,
    clear_row_tuning_cache,
    masked,
    row_masked_gemv,
)
from economize.techniques.sparsity import TEAL_BACKENDS, AutoBackend, TealConfig, triton_backend
from economize.techniques.sparsity.auto_backend import describe_problems, kernel_problems
from economize.techniques.sparsity.teal_gemv import GemvConfig, triton_available
from economize.techniques.sparsity.triton_backend import kernel_ineligibility
from helpers import VOCAB, make_tiny_model

CONFIGS = [TealConfig, CatsConfig, DejaVuConfig]
IDS = ["teal", "cats", "dejavu"]
FAST = {
    TealConfig: dict(layers=(1,), greedy_step=0.2, greedy_batches=2),
    CatsConfig: {},
    DejaVuConfig: dict(rank=16, fit_steps=20),
}


def _calibration() -> list[torch.Tensor]:
    return [torch.randint(0, VOCAB, (4, 32), generator=torch.Generator().manual_seed(0))]


# ---- reported support ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_default_configs_report_no_simulated_path(config) -> None:
    assert config().backend == "auto"
    rows = economize.backend_support(config())
    assert rows["transformers"].status is SupportStatus.REAL
    assert all(row.status is not SupportStatus.SIMULATED for row in rows.values()), rows
    for row in rows.values():
        assert row.status is SupportStatus.REAL or row.detail, row  # every refusal names its reason


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_the_test_reference_reports_its_saving_as_simulated(config) -> None:
    """The masked dense reference exists in the tests only, and the status machinery still names it simulated."""
    registry = TEAL_BACKENDS if config is TealConfig else MLP_SPARSITY_BACKENDS
    assert registry.get("reference").__module__ == "reference_backends"
    support = economize.backend_support(config(backend="reference"))["transformers"]
    assert support.status is SupportStatus.SIMULATED and support.simulation is not None


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_no_user_backend_masks_a_dense_matmul(config) -> None:
    registry = TEAL_BACKENDS if config is TealConfig else MLP_SPARSITY_BACKENDS
    for name in registry.names():
        if name == "reference":  # registered by the tests
            continue
        assert getattr(registry.get(name), "simulation", None) is None, name
        assert economize.backend_support(config(backend=name))["transformers"].status is SupportStatus.REAL, name


def test_auto_backends_are_registered_without_a_simulation() -> None:
    assert TEAL_BACKENDS.get("auto") is AutoBackend and MLP_SPARSITY_BACKENDS.get("auto") is AutoMlpBackend
    assert getattr(AutoBackend, "simulation", None) is None and getattr(AutoMlpBackend, "simulation", None) is None


# ---- refusals ------------------------------------------------------------------------------------------------------


def test_kernel_ineligibility_names_the_reason() -> None:
    assert kernel_ineligibility(nn.Linear(4, 4)) == "a weight on cpu"
    assert "not an nn.Linear" in str(kernel_ineligibility(nn.Conv1d(4, 4, 1)))
    if torch.cuda.is_available():
        assert "float32" in str(kernel_ineligibility(nn.Linear(4, 4, device="cuda")))
        assert kernel_ineligibility(nn.Linear(4, 4, device="cuda", dtype=torch.bfloat16)) is None


def test_describe_problems_summarizes_long_lists() -> None:
    problems = {f"map {i}": "a weight on cpu" for i in range(6)}
    text = describe_problems(problems)
    assert text.count("a weight on cpu") == 4 and text.endswith("and 2 more")
    assert describe_problems({"map": "x"}) == "map: x"


def test_kernel_problems_without_triton_refuse_every_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(triton_backend, "triton_available", lambda: False)
    assert kernel_problems({"a": nn.Linear(2, 2), "b": nn.Linear(2, 2)}) == dict.fromkeys(
        ["a", "b"], "Triton or a CUDA device is not available"
    )


USER_BACKENDS = [
    (TealConfig, "auto"),
    (TealConfig, "triton"),
    (TealConfig, "triton_autotune"),
    (CatsConfig, "auto"),
    (CatsConfig, "triton"),
    (DejaVuConfig, "auto"),
    (DejaVuConfig, "triton"),
]


@pytest.mark.parametrize(("config", "backend"), USER_BACKENDS, ids=lambda v: v if isinstance(v, str) else v.__name__)
def test_every_backend_refuses_a_cpu_model_before_calibrating(config, backend, monkeypatch) -> None:
    """A CPU float32 model has no kernel: the attach fails with the maps and the reason, before any calibration
    batch is read, and leaves the model as it was."""
    batches = _calibration()
    read: list[int] = []

    def calibration():
        read.append(1)
        yield from batches

    base = make_tiny_model(num_layers=2)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    with pytest.raises(ConfigError, match=r"cannot serve \d+ of the \d+ maps .*(a weight on cpu|not available)"):
        economize.apply(base, config(backend=backend, **FAST[config]), calibration=calibration())
    assert not read
    assert all(torch.equal(before[k], v) for k, v in base.state_dict().items())
    assert all("forward" not in m.__dict__ for m in base.modules())


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_float32_on_cuda_is_refused(config) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    with pytest.raises(ConfigError, match="float32"):
        economize.apply(
            make_tiny_model(num_layers=2).cuda(), config(**FAST[config]), calibration=[c.cuda() for c in _calibration()]
        )


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_the_test_reference_runs_on_a_cpu_model(config) -> None:
    model = economize.apply(
        make_tiny_model(num_layers=2), config(backend="reference", **FAST[config]), calibration=_calibration()
    )
    assert config().technique in model.simulations()


# ---- GPU: the default runs the kernels -----------------------------------------------------------------------------

_kernel = pytest.mark.skipif(not triton_available(), reason="needs Triton and a CUDA GPU")


def _count_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Wrap the kernel entry points where the backends call them and count the launches."""
    from economize.techniques.mlp_sparsity import backends as mlp_backends
    from economize.techniques.sparsity import triton_backend

    counts = {"teal_gemv": 0, "row_masked_gemv": 0}

    def counting(module: object, name: str) -> None:
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    counting(triton_backend, "teal_gemv")
    counting(mlp_backends, "teal_gemv")
    counting(mlp_backends, "row_masked_gemv")
    return counts


@pytest.mark.gpu
@_kernel
@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_default_decodes_with_the_kernels_like_the_dense_reference(config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Greedy bfloat16 decoding: the default launches the sparse kernels at every step, reports no simulation and
    matches the dense reference on the step logits within bfloat16 rounding."""
    extra = {**FAST[config], "layers": (1, 2)} if config is TealConfig else FAST[config]
    prompt = torch.randint(0, VOCAB, (1, 8), generator=torch.Generator().manual_seed(1)).cuda()
    calibration = [c.cuda() for c in _calibration()]
    logits, tokens = {}, {}
    for backend in ("reference", "auto"):
        torch.manual_seed(0)
        base = make_tiny_model(num_layers=2).to("cuda", torch.bfloat16)
        model = economize.apply(base, config(sparsity=0.5, backend=backend, **extra), calibration=calibration)
        if backend == "auto":
            assert model.simulations() == {}
            counts = _count_calls(monkeypatch)
        # the step logits as the loop computes them (generate's output_logits would be a dense recomputation,
        # which economize refuses for activation sparsity)
        steps: list[torch.Tensor] = []
        hook = base.lm_head.register_forward_hook(lambda m, i, out, steps=steps: steps.append(out[:, -1].float()))
        try:
            tokens[backend] = model.generate(prompt, max_new_tokens=12, do_sample=False)
        finally:
            hook.remove()
        logits[backend] = torch.stack(steps[:12])
    assert counts["teal_gemv"] >= 11  # every decoding step (the prefill takes the exact dense path)
    if config is not TealConfig:
        assert counts["row_masked_gemv"] >= 11
    reference = logits["reference"]
    assert float((logits["auto"] - reference).norm() / reference.norm()) < 3e-2
    assert (tokens["auto"] == tokens["reference"]).float().mean() > 0.8


# ---- launch plans and autotuning of the MLP kernels ----------------------------------------------------------------


def test_kernel_plan_picks_the_config_by_call_size() -> None:
    one, many = RowGemvConfig(16, 256, 8, 2), RowGemvConfig(64, 64, 4, 2)
    plan = KernelPlan(one, many)
    assert plan.config(1) == one and plan.config(5) == many and plan.max_rows == 16
    assert KernelPlan().config(1) is None  # the kernel's heuristic


def test_the_triton_backend_keeps_its_class_configs() -> None:
    linear = nn.Linear(8, 8)
    assert TritonMlpBackend().row_plan(linear) == KernelPlan(None, None)
    assert TritonMlpBackend().gemv_plan(linear) == KernelPlan(None, None)


@pytest.mark.gpu
@_kernel
def test_row_tuner_caches_a_config_that_matches_the_reference() -> None:
    clear_row_tuning_cache()
    tuner = RowTuner(grid_one_row=((16, 32), (128, 256), (4,)), grid_many_rows=((32,), (64,), (4,)), reps=3)
    weight = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    tuning = tuner.tune(weight)
    assert tuner.tune(weight) is tuning and tuning.one_row_speedup > 0 and tuning.many_rows_speedup > 0
    x = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
    keep = torch.rand(1, 2048, device="cuda") < 0.5
    reference = (x.float() @ weight.float().t()) * keep
    out = row_masked_gemv(x, weight, keep, tuning.one_row).float()
    assert float((out - reference).norm() / reference.norm()) < 1e-2
    assert bool((out[~keep] == 0).all())


@pytest.mark.gpu
@_kernel
def test_a_one_row_plan_runs_larger_calls_row_by_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan of one row per call runs a call of several rows as one kernel launch per row; the output is the
    same."""

    class OneRow(TritonMlpBackend):
        def row_plan(self, linear: nn.Linear) -> KernelPlan[RowGemvConfig]:
            return KernelPlan(max_rows=1)

        def gemv_plan(self, linear: nn.Linear) -> KernelPlan[GemvConfig]:
            return KernelPlan(max_rows=1)

    torch.manual_seed(0)
    mlp = make_tiny_model(num_layers=1).to("cuda", torch.bfloat16).model.layers[0].mlp
    gated = GatedMlp(mlp, CatsConfig())
    ops = OneRow().ops(gated)
    counts = _count_calls(monkeypatch)
    for rows, launches in ((1, 1), (4, 4)):
        x = torch.randn(rows, mlp.up_proj.in_features, device="cuda", dtype=torch.bfloat16)
        keep = torch.rand(rows, mlp.up_proj.out_features, device="cuda") < 0.5
        before = dict(counts)
        h = ops.rows(x, mlp.up_proj, keep)
        out = ops.cols(h, mlp.down_proj)
        assert counts["row_masked_gemv"] - before["row_masked_gemv"] == launches
        assert counts["teal_gemv"] - before["teal_gemv"] == launches
        torch.testing.assert_close(h, masked(mlp.up_proj(x), keep), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out, mlp.down_proj(h), atol=2e-2, rtol=2e-2)
    ops.remove()


@pytest.mark.gpu
@_kernel
def test_auto_mlp_backend_installs_tuned_plans() -> None:
    torch.manual_seed(0)
    mlp = make_tiny_model(num_layers=1).to("cuda", torch.bfloat16).model.layers[0].mlp
    gated = GatedMlp(mlp, CatsConfig())
    backend = AutoMlpBackend()
    plan = backend.row_plan(mlp.up_proj)
    assert plan.one_row == backend.row_tuner.tune(mlp.up_proj.weight).one_row
    assert backend.gemv_plan(mlp.down_proj).one_row == backend.gemv_tuner.tune(mlp.down_proj.weight).one_row
    ops = backend.ops(gated)
    assert isinstance(ops, TritonOps)
    ops.remove()

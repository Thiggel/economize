"""The ``"triton"`` TEAL backend: the sparse GEMV of :mod:`.teal_gemv` in place of the maps' dense matmul.

``install`` stores the weight of every map transposed (``W^T`` row-major, presented to the rest of the model as the
usual ``[out, in]`` parameter, so ``F.linear``, state dicts and other techniques see the same values and shape; the
storage is replaced, never duplicated) and replaces the map's ``forward``. What a call runs depends on the mode the
:class:`~.sparsify.PhasePolicy` gives it:

* ``"all"``: every row runs the Triton kernel, which thresholds the inputs and reads only the weight rows of the kept
  channels. A call with more than :attr:`TritonBackend.max_rows` rows (tokens times sequences) runs the kernel on
  consecutive blocks of at most that many rows;
* ``"second_half"``: the last ``max(1, S // 2)`` positions of every sequence run the kernel as above, the others the
  dense matmul on their unchanged inputs;
* ``"dense"``: the map's dense matmul on the unchanged input (nothing is sparsified, so nothing is saved or claimed).

No call computes a thresholded input with the dense matmul. A call under autograd runs the same kernel forward and
a backward of masked dense matmuls (:class:`_SparseGemv`), which trains through the sparsified maps without changing
the forward. :meth:`TealBackend.check` refuses, before calibration, every map the kernel cannot serve (no Triton or
CUDA, a CPU, float32, quantized or packed weight), and a map whose weight another technique replaced after the
install raises at its next call. :meth:`Installed.remove` restores the row-major storage and the original ``forward``.

With several rows a weight row is read when any row of the block keeps its channel. Independent rows at 40-50%
sparsity keep nearly every channel from four rows on, and the kernel then runs at about the speed of the dense matmul
(slower on large blocks, where cuBLAS reuses each weight tile over many rows); rows with a common magnitude pattern
keep the per-token saving. TEAL's default policy keeps the exact passes (prefill, verification) dense for this reason.
``scripts/bench_teal_kernel.py`` measures both cases.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...core.metadata import WeightAccess
from ...errors import ConfigError
from ...runtime.phase import current_phase
from .backends import TEAL_BACKENDS, Installed, Removable, TealBackend
from .sparsify import PhasePolicy, layer_tokens, sparsify_tokens
from .teal_gemv import MAX_ROWS, GemvConfig, teal_gemv, triton_available

__all__ = [
    "TritonBackend",
    "describe_problems",
    "is_patched",
    "kernel_eligible",
    "kernel_ineligibility",
    "kernel_problems",
    "metering",
]

_KERNEL_DTYPES = (torch.bfloat16, torch.float16)

#: How many offending maps an error message names before it summarizes the rest.
_SHOWN = 4


def kernel_ineligibility(module: nn.Module) -> str | None:
    """Why the kernel cannot serve ``module`` (a few words), or ``None`` when it can: an ``nn.Linear`` with a plain
    two-dimensional bfloat16 or float16 weight on a CUDA device."""
    weight = getattr(module, "weight", None)
    if not isinstance(module, nn.Linear):
        return f"a {type(module).__name__}, not an nn.Linear"
    if not isinstance(weight, Tensor) or type(weight.data) is not Tensor or weight.dim() != 2:
        return f"a {type(weight.data if isinstance(weight, Tensor) else weight).__name__} weight (quantized or packed)"
    if not weight.is_cuda:
        return f"a weight on {weight.device.type}"
    if weight.dtype not in _KERNEL_DTYPES:
        return f"a {str(weight.dtype).removeprefix('torch.')} weight (the kernel takes bfloat16 or float16)"
    return None


def kernel_eligible(module: nn.Module) -> bool:
    """Whether the kernel can serve ``module`` (:func:`kernel_ineligibility` finds no reason against it)."""
    return kernel_ineligibility(module) is None


def kernel_problems(modules: Mapping[str, nn.Module]) -> dict[str, str]:
    """Why the sparse kernel cannot serve each map of ``modules`` that it cannot serve (name to reason).

    Without Triton or a CUDA device every map is refused with that reason.
    """
    if not triton_available():
        return dict.fromkeys(modules, "Triton or a CUDA device is not available")
    return {name: reason for name, module in modules.items() if (reason := kernel_ineligibility(module)) is not None}


def describe_problems(problems: Mapping[str, str]) -> str:
    """``"layer 1.q_proj: a weight on cpu; ..."`` for the first few entries of ``problems``, then a count."""
    items = [f"{name}: {reason}" for name, reason in list(problems.items())[:_SHOWN]]
    if len(problems) > _SHOWN:
        items.append(f"and {len(problems) - _SHOWN} more")
    return "; ".join(items)


#: Meters of :func:`metering`: map to a callback that receives the input the map multiplies.
_METERS: ContextVar[Mapping[nn.Module, Callable[[Tensor], None]] | None] = ContextVar(
    "economize_teal_meters", default=None
)


@contextmanager
def metering(meters: Mapping[nn.Module, Callable[[Tensor], None]]) -> Iterator[None]:
    """Hand every patched map of ``meters`` the input it effectively multiplies (zeros where the kernel drops a
    channel) while the context is open; :func:`.model.measure_sparsity` counts them. Metering builds the
    thresholded input as an extra tensor, so it costs time and is meant for measurements."""
    token = _METERS.set(meters)
    try:
        yield
    finally:
        _METERS.reset(token)


def _call_mode(x: Tensor, policy: PhasePolicy) -> str:
    """The mode :func:`.sparsify.sparsify_tokens` applies to ``x`` in the current phase."""
    layout = layer_tokens()
    if layout is None and x.dim() < 2:
        return "all"
    tokens = layout[1] if layout is not None else x.shape[-2]
    return policy.mode(current_phase(), tokens)


def _kernel_rows(
    x: Tensor, weight: Tensor, threshold: Tensor, configs: Mapping[int, GemvConfig], max_rows: int
) -> Tensor:
    """``sparsify(x, threshold) @ weight^T`` for ``x`` ``[M, in]``: one kernel call per block of ``max_rows`` rows."""
    weight_t = weight.t()
    blocks = [
        teal_gemv(x[start : start + max_rows], weight_t, threshold, configs.get(min(max_rows, x.shape[0] - start)))
        for start in range(0, x.shape[0], max_rows)
    ]
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks)


class _SparseGemv(torch.autograd.Function):
    """``sparsify(x, t) @ W^T`` with the kernel forward (in blocks of at most ``max_rows`` rows) and the gradient
    of that function: ``dx = (dy @ W) * 1[|x| > t]``, ``dW = dy^T @ sparsify(x, t)``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        weight: Tensor,
        threshold: Tensor,
        configs: Mapping[int, GemvConfig],
        max_rows: int,
    ) -> Tensor:
        ctx.save_for_backward(x, weight, threshold)
        return _kernel_rows(x, weight, threshold, configs, max_rows)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None, None, None]:
        x, weight, threshold = ctx.saved_tensors
        keep = x.abs() > threshold
        grad_x = (grad @ weight) * keep if ctx.needs_input_grad[0] else None
        grad_w = grad.t() @ (x * keep) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, None, None, None


class _KernelPatch:
    """The transposed storage and replaced ``forward`` of one map; :meth:`remove` undoes both."""

    def __init__(self, name: str, module: nn.Linear, threshold: Tensor, policy: PhasePolicy, max_rows: int) -> None:
        self.name = name
        self.module = module
        self.threshold = threshold
        self.policy = policy
        #: Rows of one kernel call; larger calls run the kernel on blocks of this many rows (at most 16).
        self.max_rows = max_rows
        #: Launch parameters per row count; a missing row count uses :func:`.teal_gemv.default_config`.
        self.configs: dict[int, GemvConfig] = {}
        self._had_forward = "forward" in module.__dict__
        self._previous_forward = module.__dict__.get("forward")
        weight = module.weight
        weight.data = weight.data.t().contiguous().t()  # [out, in] view of a row-major [in, out] buffer
        self._storage_ptr = weight.data.data_ptr()
        module.__dict__["forward"] = self.forward  # instance attribute over the method

    def forward(self, x: Tensor) -> Tensor:
        module = self.module
        mode = _call_mode(x, self.policy)
        meters = _METERS.get()
        if meters is not None and (meter := meters.get(module)) is not None:
            meter(sparsify_tokens(x.detach(), self.threshold, self.policy))
        if mode == "dense":
            return F.linear(x, module.weight, module.bias)
        self._check(x)
        if mode == "all":
            return self._sparse(x)
        return self._second_half(x)

    def _check(self, x: Tensor) -> None:
        weight = self.module.weight
        if type(weight.data) is not Tensor or weight.data_ptr() != self._storage_ptr or not weight.t().is_contiguous():
            raise RuntimeError(
                f"TEAL's sparse GEMV on map {self.name}: the weight was replaced after TEAL was installed (another "
                "technique rewrote it), so the kernel's transposed storage is gone; detach TEAL and attach it again"
            )
        if x.dtype != weight.dtype:
            raise RuntimeError(
                f"TEAL's sparse GEMV on map {self.name} takes inputs in the weight's dtype {weight.dtype}, "
                f"got {x.dtype}"
            )

    def _sparse(self, x: Tensor) -> Tensor:
        """The kernel over every row of ``x`` (``[..., in]``), plus the bias."""
        weight, bias = self.module.weight, self.module.bias
        rows = x.shape[:-1].numel()
        if rows == 0:
            return F.linear(x, weight, bias)  # no rows: no multiply-adds either way
        flat = x.reshape(rows, x.shape[-1])
        if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
            out = cast(Tensor, _SparseGemv.apply(flat, weight, self.threshold, self.configs, self.max_rows))
        else:
            out = _kernel_rows(flat, weight, self.threshold, self.configs, self.max_rows)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def _second_half(self, x: Tensor) -> Tensor:
        """Dense matmul on the first positions of every sequence, the kernel on the last ``max(1, S // 2)``."""
        shape = x.shape
        layout = layer_tokens()
        if layout is not None and shape[:-1].numel() == layout[0] * layout[1]:
            x = x.reshape(*layout, shape[-1])
        elif x.dim() < 2:
            return self._sparse(x)
        half = max(1, x.shape[-2] // 2)
        head = F.linear(x[..., :-half, :], self.module.weight, self.module.bias)
        tail = self._sparse(x[..., -half:, :])
        return torch.cat((head, tail), dim=-2).reshape(*shape[:-1], tail.shape[-1])

    def remove(self) -> None:
        module = self.module
        if self._had_forward:
            module.__dict__["forward"] = self._previous_forward
        else:
            module.__dict__.pop("forward", None)
        weight = module.weight
        if isinstance(weight, Tensor) and weight.data.data_ptr() == self._storage_ptr:
            weight.data = weight.data.contiguous()


def is_patched(module: nn.Module) -> bool:
    """Whether ``module``'s forward is a TEAL kernel patch (:func:`metering` reaches it)."""
    forward = module.__dict__.get("forward")
    return isinstance(getattr(forward, "__self__", None), _KernelPatch)


@TEAL_BACKENDS.register("triton")
class TritonBackend(TealBackend):
    """TEAL's sparse GEMV (Triton) on every sparsified call (see the module docstring).

    Attributes:
        max_rows: Rows of one kernel call (at most 16); a call with more rows runs the kernel on blocks of this many.
    """

    max_rows: int = MAX_ROWS
    weight_access = WeightAccess(
        "TEAL's sparse Triton GEMV",
        alternative="TEAL runs only on its kernel, which needs plain bfloat16 or float16 nn.Linear weights on CUDA",
    )

    def check(self, modules: Mapping[str, nn.Module]) -> None:
        """Raise a :class:`~economize.errors.ConfigError` unless the kernel can serve every map of ``modules``."""
        problems = kernel_problems(modules)
        if problems:
            raise ConfigError(
                f"TEAL runs on its sparse Triton GEMV, which cannot serve {len(problems)} of the {len(modules)} maps "
                f"({describe_problems(problems)}). Load the model in bfloat16 or float16 on a CUDA device with "
                "Triton installed; TEAL has no CPU, float32 or quantized-weight kernel, and a dense matmul over "
                "thresholded inputs would give TEAL's outputs without its saving."
            )

    def install(
        self, modules: Mapping[str, nn.Module], thresholds: Mapping[str, Tensor], policy: PhasePolicy | str
    ) -> Installed:
        self.check(modules)
        policy = PhasePolicy.coerce(policy)
        max_rows = max(1, min(self.max_rows, MAX_ROWS))
        handles: list[Removable] = []
        try:
            for name, module in modules.items():
                patch = _KernelPatch(name, cast(nn.Linear, module), thresholds[name], policy, max_rows)
                handles.append(patch)
                self.configure(patch)
        except BaseException:
            for handle in handles:
                handle.remove()
            raise
        return Installed(handles)

    def configure(self, patch: _KernelPatch) -> None:
        """Choose the launch parameters of one installed map (:attr:`_KernelPatch.configs`). The base backend keeps
        the heuristic of :func:`.teal_gemv.default_config`; :class:`.triton_autotune.AutotuneTritonBackend` times
        a grid on the device."""

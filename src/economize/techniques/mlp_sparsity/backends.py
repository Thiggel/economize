"""Run-time backends of the gated-MLP channel sparsity techniques (``cats``, ``dejavu``).

A backend turns one MLP into two sparse operations, :meth:`MlpOps.rows` (a map whose dropped *outputs* need not
be computed: the up map, and for Deja Vu the gate map) and :meth:`MlpOps.cols` (a map whose dropped *inputs* are
exact zeros: the down map). ``triton`` runs the row-masked GEMV of :mod:`.kernel` and TEAL's column-sparse GEMV with
heuristic launch parameters; the default ``auto`` (:mod:`.auto_backend`) runs the same kernels with launch parameters
timed on the device. Both run every sparsified call on the kernels (calls of more than 16 rows in blocks of at most
16) and refuse, before calibration, an MLP whose maps the kernels cannot serve. New kernels are added as further
registered backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar, cast

import torch
from torch import Tensor, nn

from ..._identity import IdentityMap
from ...core.metadata import WeightAccess
from ...errors import ConfigError
from ...registry import Registry
from ..sparsity.teal_gemv import MAX_ROWS, GemvConfig, teal_gemv
from ..sparsity.triton_backend import describe_problems, kernel_eligible, kernel_problems
from .kernel import RowGemvConfig, row_masked_gemv
from .mlp import GatedMlp, masked

__all__ = [
    "MLP_SPARSITY_BACKENDS",
    "KernelPlan",
    "MlpOps",
    "MlpSparsityBackend",
    "TritonMlpBackend",
    "TritonOps",
]


C = TypeVar("C", RowGemvConfig, GemvConfig)


@dataclass(frozen=True)
class KernelPlan(Generic[C]):
    """How one map runs its kernel: the launch parameters by call size and the rows of one kernel call.

    Attributes:
        one_row: Launch parameters of single-row calls (``None``: the kernel's heuristic).
        many_rows: Launch parameters of calls with 2 to :attr:`max_rows` rows (``None``: the kernel's heuristic).
        max_rows: Rows of one kernel call (at most 16, the kernels' limit); a call with more rows runs the kernel on
            consecutive blocks of this many rows.
    """

    one_row: C | None = None
    many_rows: C | None = None
    max_rows: int = MAX_ROWS

    def config(self, rows: int) -> C | None:
        """The launch parameters of a call with ``rows`` rows."""
        return self.one_row if rows == 1 else self.many_rows


class MlpOps(ABC):
    """The sparse operations of one installed MLP."""

    @abstractmethod
    def rows(self, x: Tensor, linear: nn.Module, keep: Tensor) -> Tensor:
        """``linear(x)`` with the outputs outside ``keep`` (boolean, ``[..., out]``) set to exactly 0."""

    @abstractmethod
    def cols(self, h: Tensor, linear: nn.Module) -> Tensor:
        """``linear(h)`` for an input whose dropped channels are exact zeros."""

    def remove(self) -> None:
        """Undo what the backend changed on the MLP's maps at install time (nothing by default)."""


class MlpSparsityBackend(ABC):
    """Builds the :class:`MlpOps` of an MLP.

    Every backend runs kernels that skip the dropped channels; a backend that computed the dense maps and masked
    the channels would give the technique's outputs without its saving, and none is registered.

    Attributes:
        weight_access: Set when the backend's kernels read the MLP weights themselves, with the weight storages they
            read (:class:`~economize.WeightAccess`); a technique that leaves the weights in another storage is then
            refused. ``None``: the maps run their own forward.
    """

    weight_access: ClassVar[WeightAccess | None] = None

    @abstractmethod
    def ops(self, mlp: GatedMlp) -> MlpOps:
        """The operations of ``mlp`` (may prepare its maps; :meth:`MlpOps.remove` undoes it)."""

    def check(self, mlps: Mapping[int, GatedMlp]) -> None:
        """Raise a :class:`~economize.errors.ConfigError` when this backend cannot serve ``mlps`` (keyed by the
        1-indexed layer).

        The techniques call it before calibrating or fitting, so a backend that would fail at install time fails
        before the expensive part. The default accepts every MLP.
        """


MLP_SPARSITY_BACKENDS: Registry[type[MlpSparsityBackend]] = Registry(
    "MLP sparsity backend", "economize.mlp_sparsity_backends"
)


def _blocks(rows: int, max_rows: int) -> list[tuple[int, int]]:
    """``(start, stop)`` of the consecutive blocks of at most ``max_rows`` rows that cover ``rows`` rows."""
    return [(start, min(start + max_rows, rows)) for start in range(0, rows, max_rows)]


def _row_kernel(x: Tensor, weight: Tensor, keep: Tensor, plan: KernelPlan[RowGemvConfig]) -> Tensor:
    """``(x @ W^T) * keep`` for ``x`` ``[M, in]`` and ``keep`` ``[M, out]``: one row-masked GEMV per block."""
    parts = [
        row_masked_gemv(x[a:b], weight, keep[a:b], plan.config(b - a)) for a, b in _blocks(x.shape[0], plan.max_rows)
    ]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def _col_kernel(h: Tensor, weight: Tensor, zero: Tensor, plan: KernelPlan[GemvConfig]) -> Tensor:
    """``h @ W^T`` for ``h`` ``[M, in]`` with exact zeros in the dropped channels: TEAL's GEMV with threshold 0 (it
    reads only the weight rows of ``W^T`` whose input is nonzero), one call per block."""
    weight_t = weight.t()
    parts = [teal_gemv(h[a:b], weight_t, zero, plan.config(b - a)) for a, b in _blocks(h.shape[0], plan.max_rows)]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class _RowGemv(torch.autograd.Function):
    """``(x @ W^T) * keep`` with the kernel forward and the gradient of that function:
    ``dx = (dy * keep) @ W``, ``dW = (dy * keep)^T @ x`` (``keep`` has no gradient)."""

    @staticmethod
    def forward(
        ctx: Any, x: Tensor, weight: Tensor, keep: Tensor, plan: KernelPlan[RowGemvConfig]
    ) -> Tensor:
        ctx.save_for_backward(x, weight, keep)
        return _row_kernel(x, weight, keep, plan)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
        x, weight, keep = ctx.saved_tensors
        grad = masked(grad, keep)
        grad_x = grad @ weight if ctx.needs_input_grad[0] else None
        grad_w = grad.t() @ x if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, None, None


class _ColGemv(torch.autograd.Function):
    """``h @ W^T`` with the column-sparse kernel forward and the dense gradient ``dh = dy @ W``, ``dW = dy^T @ h``."""

    @staticmethod
    def forward(
        ctx: Any, h: Tensor, weight: Tensor, zero: Tensor, plan: KernelPlan[GemvConfig]
    ) -> Tensor:
        ctx.save_for_backward(h, weight)
        return _col_kernel(h, weight, zero, plan)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
        h, weight = ctx.saved_tensors
        grad_h = grad @ weight if ctx.needs_input_grad[0] else None
        grad_w = grad.t() @ h if ctx.needs_input_grad[1] else None
        return grad_h, grad_w, None, None


def _needs_grad(x: Tensor, weight: Tensor) -> bool:
    return torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)


class TritonOps(MlpOps):
    """The kernels of :class:`TritonMlpBackend` for one MLP.

    Every call runs the kernels: the row-masked GEMV on the gate and up maps it is given, TEAL's column-sparse GEMV on
    the down map, in blocks of at most :attr:`KernelPlan.max_rows` rows, with the gradients of
    :class:`_RowGemv` and :class:`_ColGemv` under autograd. Installing stores the down weight transposed (``[in, out]``
    row-major behind the same ``[out, in]`` parameter, the layout of TEAL's kernel); :meth:`remove` restores the
    row-major storage. A map that another technique replaced or rewrote after the install raises at its next call.
    """

    def __init__(self, backend: TritonMlpBackend, mlp: GatedMlp) -> None:
        self.backend = backend
        # per map object: a map that replaces gate or up later (and may reuse its address) gets no stale plan
        self._row_plans: IdentityMap[nn.Module, KernelPlan[RowGemvConfig]] = IdentityMap()
        for m in (mlp.gate, mlp.up):
            self._row_plans[m] = backend.row_plan(cast(nn.Linear, m))
        down = cast(nn.Linear, mlp.down)
        down.weight.data = down.weight.data.t().contiguous().t()
        self._down: nn.Linear | None = down
        self._storage_ptr = down.weight.data.data_ptr()
        self._zero = torch.zeros((), dtype=torch.float32, device=down.weight.device)
        self._down_plan = backend.gemv_plan(down)

    @staticmethod
    def _flat(x: Tensor, weight: Tensor, what: str) -> Tensor:
        if x.dtype != weight.dtype:
            raise RuntimeError(
                f"the sparse MLP kernel of the {what} takes inputs in the weight's dtype {weight.dtype}, got {x.dtype}"
            )
        return x.reshape(x.shape[:-1].numel(), x.shape[-1])

    def rows(self, x: Tensor, linear: nn.Module, keep: Tensor) -> Tensor:
        plan = self._row_plans.get(linear)
        weight = getattr(linear, "weight", None)
        if plan is None or not isinstance(weight, Tensor) or not kernel_eligible(linear) or weight.stride(1) != 1:
            raise RuntimeError(
                f"the row-masked GEMV cannot run the map {type(linear).__name__}: it was replaced or its weight was "
                "rewritten after the MLP sparsity technique was installed (another technique changed it); detach the "
                "technique and attach it again"
            )
        if x.shape[:-1].numel() == 0:
            return masked(cast(Tensor, linear(x)), keep)  # no rows: no multiply-adds either way
        flat = self._flat(x, weight, "gate or up map")
        mask = keep.reshape(flat.shape[0], -1)
        if _needs_grad(x, weight):
            out = cast(Tensor, _RowGemv.apply(flat, weight, mask, plan))
        else:
            out = _row_kernel(flat, weight, mask, plan)
        out = out.reshape(*x.shape[:-1], weight.shape[0])
        bias = getattr(linear, "bias", None)
        return out if bias is None else out + masked(bias.expand_as(out), keep)

    def cols(self, h: Tensor, linear: nn.Module) -> Tensor:
        down = self._down
        weight = getattr(linear, "weight", None)
        if (
            down is not linear
            or down is None
            or not isinstance(weight, Tensor)
            or type(weight.data) is not Tensor
            or weight.data_ptr() != self._storage_ptr
            or not weight.t().is_contiguous()
        ):
            raise RuntimeError(
                "TEAL's column-sparse GEMV cannot run the down map: it was replaced or its weight was rewritten after "
                "the MLP sparsity technique was installed (another technique changed it), so the kernel's transposed "
                "storage is gone; detach the technique and attach it again"
            )
        if h.shape[:-1].numel() == 0:
            return cast(Tensor, down(h))
        flat = self._flat(h, weight, "down map")
        if _needs_grad(h, weight):
            out = cast(Tensor, _ColGemv.apply(flat, weight, self._zero, self._down_plan))
        else:
            out = _col_kernel(flat, weight, self._zero, self._down_plan)
        if down.bias is not None:
            out = out + down.bias
        return out.reshape(*h.shape[:-1], out.shape[-1])

    def remove(self) -> None:
        down = self._down
        if down is not None and isinstance(down.weight, Tensor) and down.weight.data.data_ptr() == self._storage_ptr:
            down.weight.data = down.weight.data.contiguous()
        self._down = None


@MLP_SPARSITY_BACKENDS.register("triton")
class TritonMlpBackend(MlpSparsityBackend):
    """Row-masked GEMV for the up (and gate) maps and TEAL's column-sparse GEMV for the down map (Triton) on every
    sparsified call, with heuristic launch parameters.

    :meth:`check` refuses MLPs whose maps the kernels cannot serve (no Triton or no CUDA device, a CPU, float32,
    quantized or packed weight): a dense matmul with masked channels would give the technique's outputs without its
    saving. The launch parameters of every map come from :meth:`row_plan` and :meth:`gemv_plan`, which a subclass
    overrides to tune them (the default ``auto`` backend times them on the device, :mod:`.autotune`).

    Attributes:
        row_config: Launch parameters of the row-masked kernel (``None``: :func:`.kernel.default_row_config`).
        gemv_config: Launch parameters of TEAL's kernel (``None``: its default heuristic).
    """

    row_config: ClassVar[RowGemvConfig | None] = None
    gemv_config: ClassVar[GemvConfig | None] = None
    weight_access = WeightAccess(
        "the sparse Triton GEMV of the MLP maps",
        alternative="CATS and Deja Vu run only on their kernels, which need plain bfloat16 or float16 nn.Linear "
        "weights on CUDA",
    )

    def check(self, mlps: Mapping[int, GatedMlp]) -> None:
        """Raise a :class:`~economize.errors.ConfigError` unless the kernels can serve the gate, up and down maps of
        every MLP in ``mlps`` (keyed by the 1-indexed layer)."""
        maps = {
            f"layer {index} {part}": getattr(mlp, part)
            for index, mlp in mlps.items()
            for part in ("gate", "up", "down")
        }
        problems = kernel_problems(maps)
        if problems:
            raise ConfigError(
                f"MLP channel sparsity runs on the sparse Triton GEMV kernels, which cannot serve {len(problems)} "
                f"of the {len(maps)} maps ({describe_problems(problems)}). Load the model in bfloat16 or float16 on "
                "a CUDA device with Triton installed; CATS and Deja Vu have no CPU, float32 or quantized-weight "
                "kernel, and dense maps with masked channels would give their outputs without their saving."
            )

    def row_plan(self, linear: nn.Linear) -> KernelPlan[RowGemvConfig]:
        """How the row-masked kernel runs the up (or gate) map ``linear``: :attr:`row_config` for every call size."""
        return KernelPlan(self.row_config, self.row_config)

    def gemv_plan(self, linear: nn.Linear) -> KernelPlan[GemvConfig]:
        """How TEAL's kernel runs the down map ``linear``: :attr:`gemv_config` for every call size."""
        return KernelPlan(self.gemv_config, self.gemv_config)

    def ops(self, mlp: GatedMlp) -> MlpOps:
        self.check({0: mlp})  # the techniques check with the real layer indices before calibrating
        return TritonOps(self, mlp)

"""Registry of storage kernels for 2:4-pruned weights, and the timing policy that picks one per weight shape.

Every entry turns a dense weight that satisfies the 2:4 pattern into the ``torch.sparse`` semi-structured tensor
``nn.Linear`` should hold (cuSPARSELt or CUTLASS sparse tensor cores), which keeps half the values plus metadata. The
sparse kernels are often slower than the dense GEMM. On an A100 80GB PCIe (torch 2.13, CUDA 13) at 1-8 decode tokens
and Gemma-4-31B shapes, CUTLASS runs the MLP up/gate maps (21504 x 5376) 0.75-0.94x as fast as dense, the down map
0.46-0.53x and the attention maps 0.3-0.4x, and cuSPARSELt 0.06-0.18x; there the saving is the halved weight memory,
not time. ``"auto"`` times both sparse kernels on the shape of each weight at decode
token counts and keeps the faster one; every weight stays sparse (a masked dense weight is never kept, since it would
hold the zeros at full memory and cost)::

    PruneConfig(sparsity="2:4", semi_structured=True, semi_structured_kernel="auto")

A new kernel is added by registration::

    from economize.techniques.prune import SEMI_STRUCTURED_KERNELS, SemiStructuredKernel

    SEMI_STRUCTURED_KERNELS.register("my_kernel", SemiStructuredKernel(convert=my_convert, available=my_check))
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ...core.metadata import Simulation, WeightStorage
from ...errors import ConfigError
from ...registry import Registry

__all__ = [
    "AUTO_CANDIDATES",
    "AUTO_TOKENS",
    "SEMI_STRUCTURED_KERNELS",
    "SemiStructuredKernel",
    "auto_choice",
    "clear_auto_cache",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SemiStructuredKernel:
    """One way to store (and multiply with) a 2:4-pruned weight.

    Attributes:
        convert: Maps a 2:4 dense CUDA weight (fp16 / bf16, shape ``(out, in)``) to the tensor the linear layer
            stores; it may raise when the shape is unsupported.
        available: Whether the kernel can run on a CUDA device.
        description: One line for listings.
        simulation: Set when the kernel does not realize a saving it claims (see :class:`~economize.Simulation`);
            the registered kernels all store sparse tensors and leave it ``None``.
        storage: How the stored weight looks to a kernel that reads it itself.
    """

    convert: Callable[[torch.Tensor], torch.Tensor]
    available: Callable[[torch.device], bool]
    description: str = ""
    simulation: Simulation | None = None
    storage: WeightStorage = WeightStorage.SEMI_STRUCTURED


SEMI_STRUCTURED_KERNELS: Registry[SemiStructuredKernel] = Registry(
    "semi-structured kernel", "economize.semi_structured_kernels"
)

#: Kernels ``"auto"`` times, in order of preference on ties.
AUTO_CANDIDATES: tuple[str, ...] = ("cusparselt", "cutlass")
#: Token counts (rows of the activation) ``"auto"`` times each kernel at; the summed time decides.
AUTO_TOKENS: tuple[int, ...] = (1, 8)

_AUTO_CACHE: dict[tuple[object, ...], str] = {}


def _sm80(device: torch.device) -> bool:
    return (
        torch.cuda.is_available()
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and hasattr(torch.sparse, "to_sparse_semi_structured")
    )


def _cusparselt_available(device: torch.device) -> bool:
    backend = getattr(torch.backends, "cusparselt", None)
    return _sm80(device) and backend is not None and bool(backend.is_available())


def _cutlass_convert(weight: torch.Tensor) -> torch.Tensor:
    return torch.sparse.SparseSemiStructuredTensorCUTLASS.from_dense(weight)


def _cusparselt_convert(weight: torch.Tensor) -> torch.Tensor:
    return torch.sparse.SparseSemiStructuredTensorCUSPARSELT.from_dense(weight)


SEMI_STRUCTURED_KERNELS.register(
    "default",
    SemiStructuredKernel(
        convert=torch.sparse.to_sparse_semi_structured,
        available=_sm80,
        description="torch.sparse.to_sparse_semi_structured: PyTorch's default sparse backend (cuSPARSELt if built)",
    ),
)
SEMI_STRUCTURED_KERNELS.register(
    "cusparselt",
    SemiStructuredKernel(
        convert=_cusparselt_convert, available=_cusparselt_available, description="cuSPARSELt sparse tensor cores"
    ),
)
SEMI_STRUCTURED_KERNELS.register(
    "cutlass",
    SemiStructuredKernel(convert=_cutlass_convert, available=_sm80, description="CUTLASS sparse tensor cores"),
)


def _time_ms(weight: torch.Tensor, inputs: Sequence[torch.Tensor], reps: int) -> float:
    """Median ms of one round of ``F.linear`` over ``inputs`` (eager, CUDA events, after warmup)."""

    def run() -> None:
        for x in inputs:
            F.linear(x, weight)

    for _ in range(3):
        run()
    torch.cuda.synchronize(weight.device)
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(4):
            run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 4)
    return statistics.median(times)


def auto_choice(
    weight: torch.Tensor,
    candidates: Sequence[str] = AUTO_CANDIDATES,
    tokens: Sequence[int] = AUTO_TOKENS,
    reps: int = 10,
) -> str:
    """Name of the fastest of ``candidates`` for ``weight``'s shape, dtype and device at ``tokens`` rows.

    Kernels that are unavailable or fail to convert or run on the shape are skipped. The result is cached per
    (shape, dtype, device name, candidates, tokens) for the process.

    Raises:
        ConfigError: No candidate stores the weight (the shape is not supported by any sparse kernel).
    """
    device = weight.device
    key = (tuple(weight.shape), weight.dtype, torch.cuda.get_device_name(device), tuple(candidates), tuple(tokens))
    if key in _AUTO_CACHE:
        return _AUTO_CACHE[key]
    inputs = [torch.randn(m, weight.shape[1], device=device, dtype=weight.dtype) for m in tokens]
    timings: dict[str, float] = {}
    stored: torch.Tensor | None
    for name in candidates:
        kernel = SEMI_STRUCTURED_KERNELS.get(name)
        if not kernel.available(device):
            continue
        try:
            stored = kernel.convert(weight.detach())
            timings[name] = _time_ms(stored, inputs, reps)
        except (RuntimeError, ValueError, NotImplementedError) as error:
            logger.debug("semi-structured kernel %r unusable for %s: %s", name, tuple(weight.shape), error)
        finally:
            stored = None  # free a sparse copy before the next candidate
    if not timings:
        raise ConfigError(
            f"no semi-structured kernel of {', '.join(candidates)} stores a {tuple(weight.shape)} {weight.dtype} "
            f"weight on {torch.cuda.get_device_name(device)}; exclude that map from pruning (PruneConfig.exclude)"
        )
    best = min(timings, key=timings.__getitem__)
    logger.info(
        "semi-structured kernel for %s %s: %s (%s)",
        tuple(weight.shape),
        weight.dtype,
        best,
        ", ".join(f"{k} {v * 1e3:.1f} us" for k, v in timings.items()),
    )
    _AUTO_CACHE[key] = best
    return best


def clear_auto_cache() -> None:
    """Forget the cached ``"auto"`` choices (e.g. after changing :data:`AUTO_CANDIDATES`)."""
    _AUTO_CACHE.clear()


def _auto_convert(weight: torch.Tensor) -> torch.Tensor:
    return SEMI_STRUCTURED_KERNELS.get(auto_choice(weight)).convert(weight)


SEMI_STRUCTURED_KERNELS.register(
    "auto",
    SemiStructuredKernel(
        convert=_auto_convert,
        available=lambda device: device.type == "cuda",
        description="time cuSPARSELt / CUTLASS per weight shape at decode token counts and keep the faster",
    ),
)

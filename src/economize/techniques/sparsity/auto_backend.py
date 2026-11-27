"""The default TEAL backend ``"auto"``: the sparse Triton GEMV with launch parameters timed on the device.

``auto`` installs what :class:`~.triton_autotune.AutotuneTritonBackend` installs: the sparse GEMV of
:class:`~.triton_backend.TritonBackend` with launch parameters timed on the device once per map shape. On an H100 NVL
at one decode row and 50% sparsity the tuned kernel runs the maps of a Llama-3-8B-shaped model at 1.30-1.71x the dense
cuBLAS GEMV, where the untuned heuristic of ``"triton"`` reaches 1.10-1.44x. Calls with several independent rows keep
almost the union of their channels, so the kernel rarely wins there; TEAL's default policy keeps the exact passes
(prefill, verification) dense, and the calls it sparsifies run the kernel in blocks of up to 16 rows.

Like every TEAL backend it raises a :class:`~economize.errors.ConfigError` at attach time, before calibration, that
names the maps the kernel cannot serve and the reason (no Triton or no CUDA device, a CPU, float32, quantized or
packed weight). A sparsified call therefore always runs the kernel, which reads only the weight rows of the kept
input channels.
"""

from __future__ import annotations

from .backends import TEAL_BACKENDS
from .triton_autotune import AutotuneTritonBackend
from .triton_backend import describe_problems, kernel_problems

__all__ = ["AutoBackend", "describe_problems", "kernel_problems"]


@TEAL_BACKENDS.register("auto")
class AutoBackend(AutotuneTritonBackend):
    """TEAL's sparse GEMV (Triton) with launch parameters timed per map shape (see the module docstring)."""

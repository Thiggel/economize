"""The default MLP sparsity backend ``"auto"``: the Triton kernels with launch parameters timed on the device.

``auto`` runs the kernels of :class:`~.backends.TritonMlpBackend`: the row-masked GEMV of :mod:`.kernel` computes
only the kept rows of the up map (and of the gate map under Deja Vu), and TEAL's column-sparse GEMV reads only the
kept columns of the down map. It times the launch parameters of every map shape on the device when it is installed
(:class:`.autotune.RowTuner` for the up and gate maps, :class:`~economize.techniques.sparsity.AutotuneTritonBackend`
for the down map). On an H100 NVL at 50% kept channels this lifts the up map of a Llama-3-8B-shaped MLP from 1.44x to
1.72x the dense GEMV and its down map from 1.44x to 1.71x.

Like ``"triton"`` it raises a :class:`~economize.errors.ConfigError` before calibration that names the maps the
kernels cannot serve and the reason (no Triton or no CUDA device, a CPU, float32, quantized or packed weight). Every
sparsified call runs the kernels, calls of more than 16 rows (tokens times sequences) in blocks of 16. Independent
rows keep almost the union of their channels, so blocks of many rows save little and can be slower than the dense
matmul; the default ``prefill="dense"`` therefore runs the exact passes (prefill, verification) on the original
dense MLP, which sparsifies nothing and claims no saving.
"""

from __future__ import annotations

from typing import ClassVar

from torch import nn

from ..sparsity.teal_gemv import GemvConfig
from ..sparsity.triton_autotune import AutotuneTritonBackend
from .autotune import RowTuner
from .backends import MLP_SPARSITY_BACKENDS, KernelPlan, TritonMlpBackend
from .kernel import RowGemvConfig

__all__ = ["AutoMlpBackend"]


@MLP_SPARSITY_BACKENDS.register("auto")
class AutoMlpBackend(TritonMlpBackend):
    """The Triton kernels of :class:`~.backends.TritonMlpBackend` with launch parameters tuned per map shape.

    Attributes:
        row_tuner: Times the row-masked GEMV of the up and gate maps.
        gemv_tuner: Times TEAL's column-sparse GEMV of the down map.
    """

    row_tuner: ClassVar[RowTuner] = RowTuner()
    gemv_tuner: ClassVar[AutotuneTritonBackend] = AutotuneTritonBackend()

    def row_plan(self, linear: nn.Linear) -> KernelPlan[RowGemvConfig]:
        """The tuned launch parameters of the up (or gate) map ``linear``."""
        tuning = self.row_tuner.tune(linear.weight)
        return KernelPlan(tuning.one_row, tuning.many_rows)

    def gemv_plan(self, linear: nn.Linear) -> KernelPlan[GemvConfig]:
        """The tuned launch parameters of the down map ``linear``."""
        tuning = self.gemv_tuner.tune(linear.weight)
        return KernelPlan(tuning.one_row, tuning.many_rows)

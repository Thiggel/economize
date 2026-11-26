"""Numerical references of weight compression that exist only in the test suite.

The library stores compressed weights in their real form (packed quantized codes, 2:4 semi-structured sparse
tensors, factored low rank) and refuses configurations that would keep dense stand-ins. The tests still need the
dense functions those forms compute, to compare kernels, exports and combinations against on any device:

* :class:`ReferenceQuantBackend` (registered as ``backend="reference"``) keeps the dequantized weights in the
  model dtype, the exact function of every quantized format.
* :class:`MaskedPruneConfig` and :class:`MaskedDraftPruneConfig` accept any N:M or unstructured pattern and
  ``semi_structured=False``, and keep the masked dense weights.

``tests/conftest.py`` imports this module, so the registration happens before any test builds a config. None of
these names is reachable from a user config outside the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from torch import nn

from economize.core.metadata import Saving, Simulation, WeightStorage
from economize.techniques.draft_prune import DraftPruneConfig
from economize.techniques.prune import PruneConfig
from economize.techniques.quant import activations
from economize.techniques.quant.backends import QUANT_BACKENDS, QuantBackend

__all__ = ["REFERENCE", "MaskedDraftPruneConfig", "MaskedPruneConfig", "ReferenceQuantBackend"]

#: Name of the test-only dequantized quantization backend.
REFERENCE = "reference"


class ReferenceQuantBackend(QuantBackend):
    """Keep the dequantized weights: the quality of a format and method without its memory or speed saving."""

    options = frozenset({"activations"})
    supports_g_idx = True
    holds_codes = False
    simulation = Simulation(Saving.WEIGHT_MEMORY | Saving.LATENCY, "keeps the dequantized weights (test reference)")
    storage = WeightStorage.DENSE

    def stores_float_zeros(self, config: object) -> bool:
        return True

    def apply(self, module: nn.Linear, qweight: object, config: object) -> None:
        spec = getattr(config, "activations", None)
        if spec is not None:
            activations.install(module, spec)


if REFERENCE not in QUANT_BACKENDS:
    QUANT_BACKENDS.register(REFERENCE)(ReferenceQuantBackend)


@dataclass(frozen=True)
class MaskedPruneConfig(PruneConfig):
    """:class:`PruneConfig` that may keep masked dense weights (any pattern, ``semi_structured=False``)."""

    _masked_dense: ClassVar[bool] = True


@dataclass(frozen=True)
class MaskedDraftPruneConfig(DraftPruneConfig):
    """:class:`DraftPruneConfig` that may keep masked dense drafter weights."""

    _masked_dense: ClassVar[bool] = True
    _prune_config: ClassVar[type[PruneConfig]] = MaskedPruneConfig

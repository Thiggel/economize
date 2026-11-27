"""Private switch for the test suite's numerical references of quantized weights.

A model quantized with the ``"compressed-tensors"`` backend keeps dequantized weights next to the codes it exports,
and its forward pass refuses to run outside the calibration passes of ``economize.apply``
(:func:`economize.core.calibration.calibration_pass`), since inference would spend the dense model's memory and time.
The test suite compares those dequantized weights against kernel outputs inside :func:`dequantized_forward`. Nothing
in a user config reaches this module.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

__all__: list[str] = []

_ALLOWED: ContextVar[bool] = ContextVar("economize_dequantized_forward", default=False)


@contextmanager
def dequantized_forward() -> Iterator[None]:
    """Let export-only quantized modules run their dequantized weights (test references only)."""
    token = _ALLOWED.set(True)
    try:
        yield
    finally:
        _ALLOWED.reset(token)


def dequantized_forward_allowed() -> bool:
    """Whether :func:`dequantized_forward` is active."""
    return _ALLOWED.get()

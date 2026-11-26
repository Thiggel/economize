"""TEAL's sparsification as masking pre-hooks in front of the dense matmul, for the greedy calibration search only.

The search of :func:`.model.calibrate_teal` measures the layer-output error of candidate sparsity levels on
calibration text; it needs the outputs of the sparsified layer, never its speed, so it multiplies the thresholded
inputs with the dense weights on any device. Nothing outside calibration installs these hooks, and no backend or
config reaches them: decoding always runs a kernel backend of :data:`.backends.TEAL_BACKENDS`.
"""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .sparsify import PhasePolicy, sparsify_tokens

__all__: list[str] = []


def masking_hooks(
    modules: Mapping[str, nn.Module], thresholds: Mapping[str, Tensor], policy: PhasePolicy | str
) -> list[RemovableHandle]:
    """Put ``sparsify_tokens(x, thresholds[name], policy)`` in front of every map of ``modules``; remove the
    returned handles to undo it."""
    policy = PhasePolicy.coerce(policy)
    handles: list[RemovableHandle] = []
    for name, module in modules.items():

        def hook(
            _module: nn.Module, args: tuple[Tensor, ...], threshold: Tensor = thresholds[name]
        ) -> tuple[Tensor, ...]:
            return (sparsify_tokens(args[0], threshold, policy), *args[1:])

        handles.append(module.register_forward_pre_hook(hook))
    return handles

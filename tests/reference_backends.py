"""Reference implementations of the activation-sparsity and sparse-KV-draft techniques, registered for the tests.

The library registers only paths that realize their saving: TEAL, CATS and Deja Vu run sparse Triton GEMV kernels
(CUDA, bfloat16 or float16), and the sparse KV drafters gather the budget's entries. The tests also need the plain
math of each technique on CPU float32 models, both as the oracle the real paths are compared with and to exercise
the combination logic around them on tiny models. These entries compute it with dense matmuls and masks, declare
the :class:`~economize.Simulation` they are, and exist only once the test suite imports this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import torch
from torch import Tensor, nn

from economize.core.metadata import Saving, Simulation
from economize.techniques.mlp_sparsity.backends import MLP_SPARSITY_BACKENDS, MlpOps, MlpSparsityBackend
from economize.techniques.mlp_sparsity.mlp import GatedMlp, masked
from economize.techniques.sparse_kv_draft.views import DRAFT_VIEWS, DraftView, StepMemo, _mask_memo, restrict
from economize.techniques.sparsity._reference import masking_hooks
from economize.techniques.sparsity.backends import TEAL_BACKENDS, Installed, TealBackend
from economize.techniques.sparsity.sparsify import PhasePolicy

#: The name of the reference entries in each registry.
REFERENCE = "reference"
#: The name of the reference draft view.
MASKED = "masked"


@TEAL_BACKENDS.register(REFERENCE)
class ReferenceTealBackend(TealBackend):
    """Masking pre-hooks in front of the unchanged dense matmul: TEAL's outputs, no saving."""

    simulation = Simulation(Saving.COMPUTE | Saving.LATENCY, "test reference: masks the inputs of the dense matmul")

    def install(
        self, modules: Mapping[str, nn.Module], thresholds: Mapping[str, Tensor], policy: PhasePolicy
    ) -> Installed:
        return Installed(list(masking_hooks(modules, thresholds, policy)))


class ReferenceMlpOps(MlpOps):
    """Dense maps with masked outputs."""

    def rows(self, x: Tensor, linear: nn.Module, keep: Tensor) -> Tensor:
        return masked(cast(Tensor, linear(x)), keep)

    def cols(self, h: Tensor, linear: nn.Module) -> Tensor:
        return cast(Tensor, linear(h))


@MLP_SPARSITY_BACKENDS.register(REFERENCE)
class ReferenceMlpBackend(MlpSparsityBackend):
    """Dense gate, up and down maps with masked channels: the outputs of CATS and Deja Vu, no saving."""

    simulation = Simulation(Saving.COMPUTE | Saving.LATENCY, "test reference: computes the dense MLP maps and masks")

    def ops(self, mlp: GatedMlp) -> MlpOps:
        return ReferenceMlpOps()


@DRAFT_VIEWS.register(MASKED)
class MaskedView(DraftView):
    """The layer's mask hides the entries outside the budget and the layer reads its whole cache (the oracle of the
    gathered view)."""

    def call(self, path, index, layer, hidden, args, kwargs, ctx, shared: StepMemo) -> torch.Tensor:  # type: ignore[no-untyped-def]
        mask = self.mask_of(path, index, kwargs)
        memo = _mask_memo(shared, "masked")
        restricted = cast("torch.Tensor | None", memo.get(mask)) if path.layer_independent else None
        if restricted is None:
            keep = path.keep(index, mask, ctx)
            if keep is None:
                return path.call_dense(index, layer, hidden, args, kwargs, ctx)
            restricted = restrict(mask, keep)
            if path.layer_independent:
                memo[mask] = restricted
        kwargs["attention_mask"] = restricted
        return cast(torch.Tensor, layer(hidden, *args, **kwargs))

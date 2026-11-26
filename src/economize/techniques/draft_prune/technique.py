"""The registered ``draft_prune`` technique: N:M pruning of a drafter's own modules."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn

from ...core.config import TechniqueConfig
from ...core.metadata import Family, KernelChoice, Saving, Simulation, TechniqueInfo
from ...core.technique import Capability, Technique, register_technique
from ...errors import ConfigError, IncompatibleTechniquesError
from .._drafting.drafters import own_linears
from .._weights.snapshot import ParameterSnapshot
from ..prune.methods import PRUNE_METHODS
from ..prune.semi_kernels import SEMI_STRUCTURED_KERNELS
from ..prune.semi_structured import check_storable, storage_reason, to_semi_structured
from .config import DraftPruneConfig

if TYPE_CHECKING:
    from ...arch import ArchAdapter
    from ...core.technique import AttachContext

__all__ = ["DraftPruneTechnique", "prune_draft"]

logger = logging.getLogger(__name__)

_MASKED_DENSE = Simulation(Saving.LATENCY, "keeps the drafter's masked dense weights")
_KERNEL = KernelChoice("semi_structured_kernel", SEMI_STRUCTURED_KERNELS)


@register_technique
class DraftPruneTechnique(Technique):
    """N:M pruning of the drafter's own modules (see :class:`DraftPruneConfig`).

    Lossless, because the unpruned model verifies every drafted token. It needs exactly one drafter among the
    attached techniques and must attach after it. The drafted tokens are the same with ``semi_structured`` on or
    off; only the storage of the pruned weights (and so the speed of a draft step) differs.
    """

    name: ClassVar[str] = DraftPruneConfig.technique
    config_class: ClassVar[type[DraftPruneConfig]] = DraftPruneConfig
    info = TechniqueInfo(
        family=Family.DRAFT_COMPRESSION,
        saves=Saving.LATENCY,
        lossless=True,
        requires=(Family.DRAFTING,),
        kernel=_KERNEL,
    )
    capabilities: ClassVar[Capability] = Capability.NONE
    order: ClassVar[int] = 100
    config: DraftPruneConfig

    @classmethod
    def conflict(
        cls, config: TechniqueConfig | None, other: type[Technique], other_config: TechniqueConfig | None
    ) -> str | None:
        """Also refuses a drafter with no modules of its own (:meth:`~Technique.trainable_for` empty): a
        retrieval drafter, one that runs the model's own layers, or a separate draft LM, which is kept outside the
        module tree."""
        reason = super().conflict(config, other, other_config)
        if reason is None and other.info.family is Family.DRAFTING and not other.trainable_for(other_config):
            reason = f"{cls.name} cannot be combined with {other.name}: {other.name} has no drafter modules to prune"
        return reason

    @classmethod
    def unsupported_for(cls, config: TechniqueConfig | None = None) -> str | None:
        """Why this PyTorch has no semi-structured sparse storage (see :func:`.storage_reason`); the device and
        dtype are checked at attach time."""
        config = config if isinstance(config, DraftPruneConfig) else DraftPruneConfig()
        return storage_reason(config.as_prune_config())

    @classmethod
    def simulation_for(cls, config: TechniqueConfig | None = None) -> Simulation | None:
        """``semi_structured=False`` keeps masked dense drafter weights (the simulated reference); stored 2:4 runs
        the :data:`~economize.techniques.prune.SEMI_STRUCTURED_KERNELS` entry the configuration names."""
        config = config if isinstance(config, DraftPruneConfig) else DraftPruneConfig()
        if not config.semi_structured:
            return _MASKED_DENSE
        kernel = _KERNEL.simulation(config)
        # a kernel that keeps the dense weight saves the drafter no time, whatever else it lists
        return Simulation(Saving.LATENCY, kernel.reason) if kernel is not None else None

    def attach(self, model: nn.Module, adapter: ArchAdapter, context: AttachContext | None = None) -> None:
        drafter = _the_drafter(context.techniques if context is not None else ())
        selected = own_linears(drafter, self.config.targets, self.config.exclude, adapter.model.parameters())
        if not selected:
            raise ConfigError(f"draft_prune found no prunable linear maps in drafter {drafter.name!r}")
        self._snapshot: ParameterSnapshot | None = ParameterSnapshot()
        self.summary = prune_draft(selected, self.config, self._snapshot)

    def detach(self) -> None:
        snapshot = getattr(self, "_snapshot", None)
        if snapshot is not None:
            snapshot.restore()
            self._snapshot = None


@torch.no_grad()
def prune_draft(
    modules: dict[str, nn.Linear], config: DraftPruneConfig, snapshot: ParameterSnapshot | None = None
) -> dict[str, object]:
    """Prune ``modules`` in place to ``config``'s N:M pattern and, with ``semi_structured``, store them through the
    configured kernel. Returns a summary.

    Maps whose input size ``config.m`` does not divide are left dense with a warning. The storage requirements
    (CUDA sm80+, fp16 / bf16) are checked before any weight changes. Every pruned module is taken into ``snapshot``
    first, and if pruning or converting any module fails, all of them get their original parameters back before the
    error propagates.
    """
    kept = {name: module for name, module in modules.items() if module.in_features % config.m == 0}
    skipped = sorted(set(modules) - set(kept))
    if skipped:
        logger.warning("draft_prune: %d maps with an input size not divisible by %d stay dense: %s",
                       len(skipped), config.m, ", ".join(skipped))
    if not kept:
        raise ConfigError(f"draft_prune: no selected map has an input size divisible by m={config.m}")
    prune_config = config.as_prune_config()
    check_storable(prune_config, (module for module in kept.values()))
    snapshot = snapshot if snapshot is not None else ParameterSnapshot()
    for module in kept.values():
        snapshot.take(module)
    pruner = PRUNE_METHODS.get(config.score)()
    pattern = prune_config.pattern
    zeros = total = 0
    try:
        for module in kept.values():
            pruned = pruner.prune(module.weight.detach(), None, pattern, prune_config)
            module.weight.data.copy_(pruned)
            zeros += int((pruned == 0).sum())
            total += pruned.numel()
            if config.semi_structured:
                to_semi_structured(module, config.semi_structured_kernel)
            module.weight.requires_grad_(False)  # pruned weights are not trained further
    except BaseException:
        snapshot.restore()
        raise
    return {
        "modules": len(kept),
        "pattern": config.pattern,
        "score": config.score,
        "sparsity": zeros / total if total else 0.0,
        "storage": config.semi_structured_kernel if config.semi_structured else "masked_dense",
        "skipped": skipped,
        "coverage": len(kept) / len(modules),
    }


def _the_drafter(techniques: Sequence[Technique]) -> Technique:
    drafters = [t for t in techniques if Capability.DRAFTER in t.capabilities]
    if len(drafters) != 1:
        raise IncompatibleTechniquesError(
            f"draft_prune prunes the modules of exactly one drafter technique, found {len(drafters)}"
        )
    return drafters[0]

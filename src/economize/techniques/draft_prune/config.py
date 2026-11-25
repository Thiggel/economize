"""Configuration of drafter-only N:M pruning (``draft_prune``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ...core.config import TechniqueConfig
from ...errors import ConfigError
from ...validation import check_globs, check_positive, check_registered
from ..prune.config import PruneConfig
from ..prune.methods import PRUNE_METHODS
from ..prune.semi_kernels import SEMI_STRUCTURED_KERNELS

__all__ = ["DraftPruneConfig"]


@dataclass(frozen=True)
class DraftPruneConfig(TechniqueConfig):
    """N:M pruning of the drafter's own linear maps only (the verified base model is untouched).

    Lossless: every drafted token is still verified by the unpruned model, so only the acceptance rate and the cost
    of a draft step change. The drafter's predictor, readout and full layer copies are pruned; LoRA factors and
    modules whose weights are shared with the base model are skipped.

    Args:
        n: Nonzeros kept in every group of ``m`` consecutive input weights.
        m: Group size along the input dimension. Maps whose input size ``m`` does not divide are skipped.
        score: Registered calibration-free pruning criterion (:data:`~economize.techniques.prune.PRUNE_METHODS`):
            ``"magnitude"`` (the default, lowest ``|W|``).
        semi_structured: ``True`` (the default) stores the 2:4 weights as ``torch.sparse`` semi-structured tensors
            (CUDA sm80+, fp16 / bf16) through ``semi_structured_kernel``. ``False`` keeps the masked dense weights:
            the simulated reference, which changes the acceptance rate exactly as the stored form but saves no time.
        semi_structured_kernel: Registered storage kernel for the 2:4 weights
            (:data:`~economize.techniques.prune.SEMI_STRUCTURED_KERNELS`). ``"auto"`` (the default) times dense,
            cuSPARSELt and CUTLASS per weight shape at decode token counts and keeps the fastest. Ignored with
            ``semi_structured=False``.
        targets: Globs over module names inside the drafter (``"predictor.*"``, ``"blocks.*"``).
        exclude: Globs removed from ``targets``.
    """

    technique: ClassVar[str] = "draft_prune"

    n: int = 2
    m: int = 4
    score: str = "magnitude"
    semi_structured: bool = True
    semi_structured_kernel: str = "auto"
    targets: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ("*lora*",)

    def __post_init__(self) -> None:
        check_positive("n", self.n)
        check_positive("m", self.m)
        if self.n >= self.m:
            raise ConfigError(f"draft_prune needs n < m, got {self.n}:{self.m}")
        check_registered("pruning method", self.score, PRUNE_METHODS)
        if PRUNE_METHODS.get(self.score).needs_calibration:
            raise ConfigError(f"draft_prune scores weights without calibration data; {self.score!r} needs it "
                              "(use 'magnitude')")
        check_registered("semi-structured kernel", self.semi_structured_kernel, SEMI_STRUCTURED_KERNELS)
        if self.semi_structured and (self.n, self.m) != (2, 4):
            raise ConfigError(f"semi_structured storage needs 2:4 sparsity, got {self.n}:{self.m}; pass "
                              "semi_structured=False for the masked dense weights")
        check_globs("targets", self.targets)
        check_globs("exclude", self.exclude, allow_empty=True)

    @property
    def pattern(self) -> str:
        """The N:M pattern as a string (``"2:4"``)."""
        return f"{self.n}:{self.m}"

    def as_prune_config(self) -> PruneConfig:
        """The equivalent :class:`~economize.techniques.prune.PruneConfig`, which the pruning criterion and the
        storage checks of ``prune`` read."""
        return PruneConfig(
            method=self.score,
            sparsity=self.pattern,
            targets=self.targets,
            exclude=self.exclude,
            semi_structured=self.semi_structured,
            semi_structured_kernel=self.semi_structured_kernel if self.semi_structured else "default",
        )

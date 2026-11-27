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
        n: Nonzeros kept in every group of ``m`` consecutive input weights. Only 2:4 is accepted: it is the one
            pattern with a sparse kernel (sparse tensor cores), and other patterns would keep masked dense weights.
        m: Group size along the input dimension. Maps whose input size ``m`` does not divide are skipped.
        score: Registered calibration-free pruning criterion (:data:`~economize.techniques.prune.PRUNE_METHODS`):
            ``"magnitude"`` (the default, lowest ``|W|``).
        semi_structured: The 2:4 weights are always stored as ``torch.sparse`` semi-structured tensors (CUDA sm80+,
            fp16 / bf16) through ``semi_structured_kernel``. ``False`` is refused (it would keep masked dense weights
            that save no time); the field stays so that saved configs load.
        semi_structured_kernel: Registered storage kernel for the 2:4 weights
            (:data:`~economize.techniques.prune.SEMI_STRUCTURED_KERNELS`). ``"auto"`` (the default) times cuSPARSELt
            and CUTLASS per weight shape at decode token counts and keeps the faster one.
        targets: Globs over module names inside the drafter (``"predictor.*"``, ``"blocks.*"``).
        exclude: Globs removed from ``targets``.
    """

    technique: ClassVar[str] = "draft_prune"
    #: Whether the config may keep masked dense weights (other N:M patterns, ``semi_structured=False``). Only the
    #: test suite's numerical reference subclass sets it; user configs cannot.
    _masked_dense: ClassVar[bool] = False
    #: The prune config class :meth:`as_prune_config` builds (the test reference swaps in its masked-dense one).
    _prune_config: ClassVar[type[PruneConfig]] = PruneConfig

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
        if not self._masked_dense:
            if (self.n, self.m) != (2, 4):
                raise ConfigError(f"draft_prune {self.n}:{self.m}: only 2:4 pruning has a sparse kernel (sparse "
                                  "tensor cores); other patterns would keep masked dense weights that save no time. "
                                  "Use n=2, m=4")
            if not self.semi_structured:
                raise ConfigError("semi_structured=False would keep masked dense drafter weights (no speed "
                                  "saving); 2:4 weights are always stored semi-structured (leave semi_structured "
                                  "unset)")
        elif self.semi_structured and (self.n, self.m) != (2, 4):
            raise ConfigError(f"semi_structured storage needs 2:4 sparsity, got {self.n}:{self.m}")
        check_globs("targets", self.targets)
        check_globs("exclude", self.exclude, allow_empty=True)

    @property
    def pattern(self) -> str:
        """The N:M pattern as a string (``"2:4"``)."""
        return f"{self.n}:{self.m}"

    def as_prune_config(self) -> PruneConfig:
        """The equivalent :class:`~economize.techniques.prune.PruneConfig`, which the pruning criterion and the
        storage checks of ``prune`` read."""
        return self._prune_config(
            method=self.score,
            sparsity=self.pattern,
            targets=self.targets,
            exclude=self.exclude,
            semi_structured=self.semi_structured,
            semi_structured_kernel=self.semi_structured_kernel if self.semi_structured else "default",
        )

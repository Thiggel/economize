"""The hierarchical two-model technique: loads the draft LM, applies its own techniques and builds the drafter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from ...core.metadata import Family, Saving, TechniqueInfo
from ...core.technique import AttachContext, register_technique
from ...errors import ConfigError
from ..draft_model.technique import DraftModelTechnique, check_vocabularies, load_draft_model, load_local_tokenizer
from .config import HierDraftModelConfig
from .drafter import HierDraftModelDrafter

if TYPE_CHECKING:
    from ...arch import ArchAdapter
    from ...core.model import EfficientModel
    from ...decoding.protocols import Drafter
    from ...runtime import LayerRunner

__all__ = ["HierDraftModelTechnique"]


@register_technique
class HierDraftModelTechnique(DraftModelTechnique):
    """Speculative decoding with a separate draft LM that runs economize techniques of its own.

    When it attaches, the technique loads the draft LM, then applies :attr:`HierDraftModelConfig.inner` to it with
    :func:`economize.apply` (or loads :attr:`HierDraftModelConfig.checkpoint` with :func:`economize.load`). The
    resulting :class:`~economize.EfficientModel` of the draft LM is kept outside the module tree, like the draft LM
    of :class:`~economize.techniques.draft_model.DraftModelTechnique`: neither its weights nor its techniques' weights
    are part of this technique's checkpoint, which stores the configuration alone.

    The drafter is :class:`HierDraftModelDrafter` with the drafter of the draft LM's drafting technique (if any) as
    its inner drafter.
    """

    name = HierDraftModelConfig.technique
    config_class = HierDraftModelConfig
    info = TechniqueInfo(family=Family.DRAFTING, saves=Saving.LATENCY, lossless=True)
    config: HierDraftModelConfig

    def __init__(self, config: HierDraftModelConfig, adapter: ArchAdapter) -> None:
        super().__init__(config, adapter)
        self._inner_model: list[EfficientModel] = []  # a list keeps it out of the module tree

    @property
    def inner_model(self) -> EfficientModel:
        """The draft LM with its techniques attached."""
        if not self._inner_model:
            raise RuntimeError("the draft LM is loaded when the technique attaches")
        return self._inner_model[0]

    @property
    def draft_runner(self) -> LayerRunner:
        return self.inner_model.runner

    def attach(self, model: nn.Module, adapter: ArchAdapter, context: AttachContext | None = None) -> None:
        """Load the draft LM, attach its techniques and check its vocabulary against the model's.

        Raises:
            ConfigError: An inner technique does not fit the draft LM (e.g. a jump window over KV-sharing layers of
                Gemma-4), the tokenizers differ, or the draft LM drafts with an inner drafter but its vocabulary
                differs in size from the model's.
        """
        if self._draft:
            return
        from ...core.model import apply
        from ...core.serialization import load

        draft = load_draft_model(self.config, adapter.device, adapter.dtype)
        self._draft.append(draft)
        self._runner = None
        try:
            calibration = None if context is None else context.calibration
            if self.config.checkpoint:
                inner = load(draft, self.config.checkpoint, calibration=calibration)
            else:
                inner = apply(draft, *self.config.inner, calibration=calibration)
            inner.eval().requires_grad_(False)
            self._inner_model.append(inner)
            source = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
            draft_vocab = self.draft_runner.adapter.vocab_size
            check_vocabularies(load_local_tokenizer(str(source)), load_local_tokenizer(self.config.model),
                               adapter.vocab_size, draft_vocab, draft=repr(self.config.model))
            if inner.drafting_technique is not None and draft_vocab != adapter.vocab_size:
                raise ConfigError(
                    f"the draft LM {self.config.model!r} drafts with {inner.drafting_technique.name} but has "
                    f"{draft_vocab} tokens against the model's {adapter.vocab_size}; hierarchical drafting needs "
                    "equal vocabularies"
                )
        except BaseException:
            self.detach_draft()
            raise

    def detach_draft(self) -> None:
        self._inner_model.clear()
        super().detach_draft()

    def drafter(self, runner: LayerRunner) -> HierDraftModelDrafter:
        inner_model = self.inner_model
        technique = inner_model.drafting_technique
        draft_runner = inner_model.runner

        def make_inner() -> Drafter:
            assert technique is not None
            return technique.drafter(draft_runner)

        return HierDraftModelDrafter(draft_runner, self.adapter.vocab_size,
                                     make_inner if technique is not None else None)

    def extra_repr(self) -> str:
        inner = self.config.checkpoint or "+".join(c.technique for c in self.config.inner) or "none"
        return f"model={self.config.model!r}, inner={inner!r}"

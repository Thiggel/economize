"""SGLang adapter of ``draft_prune`` (see :mod:`economize.backends.vllm.serving.draft_prune`): only the masked dense
reference (``semi_structured=False``) is served, dense."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...vllm.serving.base import Configured
from ...vllm.serving.draft_prune import DRAFT_PRUNE_DENSE, DRAFT_PRUNE_NOTE, DRAFT_PRUNE_REASON, draft_prune_level
from .base import Role, SglangPlanBuilder, SglangTechnique, Support, register_sglang_technique

if TYPE_CHECKING:
    from ....core.technique import Technique

__all__ = ["DraftPruneSglang"]


@register_sglang_technique
class DraftPruneSglang(SglangTechnique):
    """``draft_prune``: the drafter's weights are masked in place, so the drafter export writes them as they are."""

    technique = "draft_prune"
    role = Role.DRAFT_OPTION
    support = Support.UNSUPPORTED
    reason = DRAFT_PRUNE_REASON.format(engine="SGLang")

    def level(self, technique: Configured) -> Support:
        return draft_prune_level(technique)

    def reason_of(self, technique: Configured) -> str:
        """What SGLang serves for the configured storage, or why it refuses it."""
        return DRAFT_PRUNE_DENSE if self.level(technique) is Support.DENSIFIED else self.reason

    def contribute(self, technique: Technique, builder: SglangPlanBuilder) -> None:
        builder.note(self.technique, DRAFT_PRUNE_NOTE)

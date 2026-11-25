"""vLLM adapter of ``draft_prune`` (N:M pruning of the drafter's own modules).

The drafter exports write dense float weights, so vLLM serves only the masked dense reference
(``semi_structured=False``): the same drafts as the pruned drafter, at dense speed. vLLM's 2:4 GEMM runs on
compressed-tensors checkpoints of a whole model, and economize writes no such checkpoint for a hidden-state drafter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from .base import Configured, PlanBuilder, Role, Support, VllmTechnique, register_vllm_technique

if TYPE_CHECKING:
    from ....core.technique import Technique
    from ....techniques.draft_prune.config import DraftPruneConfig

__all__ = ["DRAFT_PRUNE_DENSE", "DRAFT_PRUNE_NOTE", "DRAFT_PRUNE_REASON", "DraftPruneVllm", "draft_prune_level"]

#: Why the vLLM and SGLang exports refuse a drafter stored semi-structured (``{engine}`` is the engine).
DRAFT_PRUNE_REASON = (
    "the drafter exports ({engine}'s EAGLE-3, Medusa and DFlash heads, economize's self-drafter plugin) write dense "
    "float weights, and {engine} has no checkpoint format economize writes for a 2:4 sparse hidden-state drafter; "
    "semi_structured=False serves the masked drafter dense (simulated)"
)
#: What the vLLM and SGLang exports serve for ``draft_prune(semi_structured=False)``.
DRAFT_PRUNE_DENSE = "the drafter is exported with its masked (pruned) weights in the dense dtype"
#: The note both exports add to the plan.
DRAFT_PRUNE_NOTE = "the drafter runs the masked weights in the dense dtype: same drafts, no memory or speed saving"


def draft_prune_level(technique: Configured) -> Support:
    """``DENSIFIED`` for the masked dense reference, ``UNSUPPORTED`` for semi-structured storage."""
    stored = cast("DraftPruneConfig", technique.config).semi_structured
    return Support.UNSUPPORTED if stored else Support.DENSIFIED


@register_vllm_technique
class DraftPruneVllm(VllmTechnique):
    """``draft_prune``: the drafter's weights are masked in place, so the drafter export writes them as they are."""

    technique = "draft_prune"
    role = Role.DRAFT_OPTION
    support = Support.UNSUPPORTED
    reason = DRAFT_PRUNE_REASON.format(engine="vLLM")

    def level(self, technique: Configured) -> Support:
        return draft_prune_level(technique)

    def reason_of(self, technique: Configured) -> str:
        """What vLLM serves for the configured storage, or why it refuses it."""
        return DRAFT_PRUNE_DENSE if self.level(technique) is Support.DENSIFIED else self.reason

    def contribute(self, technique: Technique, builder: PlanBuilder) -> None:
        builder.note(self.technique, DRAFT_PRUNE_NOTE)

"""vLLM adapter of ``draft_prune`` (2:4 pruning of the drafter's own modules): refused.

The drafter exports write dense float weights, and vLLM's 2:4 GEMM runs only on compressed-tensors checkpoints of a
whole model; economize writes no such checkpoint for a hidden-state drafter, so a pruned drafter would run at the
dense drafter's cost.
"""

from __future__ import annotations

from .base import Role, Support, VllmTechnique, register_vllm_technique

__all__ = ["DRAFT_PRUNE_REASON", "DraftPruneVllm"]

#: Why the vLLM and SGLang exports refuse a pruned drafter (``{engine}`` is the engine).
DRAFT_PRUNE_REASON = (
    "the drafter exports ({engine}'s EAGLE-3, Medusa and DFlash heads, economize's self-drafter plugin) write dense "
    "float weights, and {engine} has no checkpoint format economize writes for a 2:4 sparse hidden-state drafter, "
    "so the pruned drafter would run at dense cost; run draft_prune with the transformers backend"
)


@register_vllm_technique
class DraftPruneVllm(VllmTechnique):
    """``draft_prune``: refused (see the module docstring)."""

    technique = "draft_prune"
    role = Role.DRAFT_OPTION
    support = Support.UNSUPPORTED
    reason = DRAFT_PRUNE_REASON.format(engine="vLLM")

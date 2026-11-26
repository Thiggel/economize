"""SGLang adapter of ``draft_prune``: refused (see :mod:`economize.backends.vllm.serving.draft_prune`)."""

from __future__ import annotations

from ...vllm.serving.draft_prune import DRAFT_PRUNE_REASON
from .base import Role, SglangTechnique, Support, register_sglang_technique

__all__ = ["DraftPruneSglang"]


@register_sglang_technique
class DraftPruneSglang(SglangTechnique):
    """``draft_prune``: refused (the drafter exports write dense float weights)."""

    technique = "draft_prune"
    role = Role.DRAFT_OPTION
    support = Support.UNSUPPORTED
    reason = DRAFT_PRUNE_REASON.format(engine="SGLang")

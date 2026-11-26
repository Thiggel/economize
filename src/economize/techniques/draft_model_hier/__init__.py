"""Hierarchical drafting: two-model speculative decoding whose draft LM is itself accelerated by economize.

    import economize
    from economize.techniques.draft_model_hier import HierDraftModelConfig

    # the draft LM drafts with a jump predictor trained on it (an economize checkpoint of the draft LM)
    model = economize.apply(target, HierDraftModelConfig(model="google/gemma-4-E2B-it", inner="runs/e2b_jump/final"))
    # or with techniques that need no training, e.g. an int4 draft LM
    model = economize.apply(target, HierDraftModelConfig(model="google/gemma-4-E2B-it",
                                                         inner=(QuantConfig(format="int4"),)))
    model.decode(prompt_ids, 128, decoding=economize.DecodeConfig(cycle_length=5))

Every cycle the draft LM catches up on the committed tokens with all its layers, which gives the first draft
exactly, and the inner drafter (jump, EAGLE-3, early exit, ... trained on the draft LM) makes the remaining drafts.
The model verifies every draft, so decoding stays lossless.
"""

from __future__ import annotations

from .config import HierDraftModelConfig, parse_inner
from .drafter import HierDraftModelDrafter, nested_module
from .technique import HierDraftModelTechnique

__all__ = ["HierDraftModelConfig", "HierDraftModelDrafter", "HierDraftModelTechnique", "nested_module",
           "parse_inner"]

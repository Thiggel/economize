"""Drafter-only N:M pruning (``draft_prune``): 2:4 sparsity on the modules a speculative drafter owns.

Speculative decoding verifies every drafted token with the unpruned model, so pruning only the drafter is lossless:
it changes the acceptance rate and the cost of a draft step, never the output. It is the pruning analogue of
``draft_quant``::

    import economize
    from economize.techniques.draft_prune import DraftPruneConfig
    from economize.techniques.eagle3 import Eagle3Config

    model = economize.apply(hf_model, [Eagle3Config(...), DraftPruneConfig()])

Masks come from :func:`~economize.techniques.prune.nm_mask` through the calibration-free criteria of
:data:`~economize.techniques.prune.PRUNE_METHODS`; storage uses the registered
:data:`~economize.techniques.prune.SEMI_STRUCTURED_KERNELS`.
"""

from .config import DraftPruneConfig
from .technique import DraftPruneTechnique, prune_draft

__all__ = ["DraftPruneConfig", "DraftPruneTechnique", "prune_draft"]

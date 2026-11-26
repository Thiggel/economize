"""The drafter of hierarchical drafting: a draft LM whose later drafts come from an inner drafter of its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch

from ...decoding.protocols import Draft, Drafter, draft_footprint
from ...runtime import ExactPass
from ..draft_model.drafter import CATCHUP, MODULE, DraftModelDrafter

if TYPE_CHECKING:
    from ...decoding.graphs import GraphWrap
    from ...decoding.request import DraftRequest
    from ...runtime import KVCache, LayerRunner
    from .._drafting import StepWrap

__all__ = ["HierDraftModelDrafter", "nested_module"]


def nested_module(module: str | None) -> str:
    """The cost-log module of a call the inner drafter makes: ``"draft_model"`` for the draft LM's own layers,
    ``"draft_model.<module>"`` for a separate network of the inner technique (e.g. ``"draft_model.eagle3"``)."""
    if module is None or module == MODULE or module.startswith(MODULE + "."):
        return module or MODULE
    return f"{MODULE}.{module}"


class HierDraftModelDrafter(DraftModelDrafter):
    """Drafts with a draft LM whose own drafter (built by an economize technique on the draft LM) makes the later
    drafts of a cycle.

    Every proposal starts with an exact catch-up of the draft LM over the committed tokens it has not processed
    with all its layers, i.e. every position from the row's anchor (the end of the previous catch-up) on: the inner
    drafter's steps may have written partial K/V there (a jump writes layers ``m+1..r`` only). The pass captures the
    layers the inner drafter observes, so the inner drafter adopts the exact states of the last committed token
    (:meth:`~economize.decoding.Drafter.observe`), and its logits give the first draft, the token the plain draft LM
    would propose. The inner drafter then proposes the rest of the cycle on the draft LM's cache. Nothing of a
    rejected draft survives: the next catch-up recomputes every position after the anchor.

    Without an inner drafter (an inner technique that only changes the draft LM's weights, such as int4
    quantization) the drafter is :class:`~economize.techniques.draft_model.DraftModelDrafter` on the changed LM.

    Cost log: the catch-up is a ``"draft_catchup"`` event plus the first ``"draft"`` event of the network
    ``"draft_model"``, as for a plain draft LM; the inner drafter's events keep their kind and layers and are
    moved to the draft LM's networks (:func:`nested_module`).

    Args:
        runner: The layer runner of the draft LM (of the :class:`~economize.EfficientModel` built on it).
        vocab_size: Vocabulary size of the model.
        inner: Builds the inner drafter (a fresh one per call), ``None`` for none.
    """

    def __init__(self, runner: LayerRunner, vocab_size: int,
                 inner: Callable[[], Drafter] | None = None) -> None:
        super().__init__(runner, vocab_size)
        self._make_inner = inner
        self.inner: Drafter | None = inner() if inner is not None else None
        self._wrap: StepWrap | None = None
        self._graph_cache: KVCache | None = None

    def supports_tree_steps(self) -> bool:
        return self.inner is None and super().supports_tree_steps()

    def enable_graphs(self, wrap: StepWrap) -> bool:
        enabled = super().enable_graphs(wrap)
        if enabled and self.inner is not None:
            self._wrap = wrap
            # the decoder passes a GraphWrap (Drafter.enable_graphs); StepWrap is the self-drafters' narrower view
            self.inner.enable_graphs(cast("GraphWrap", wrap))
        return enabled

    def begin(self, runner: LayerRunner, cache: KVCache, batch_size: int) -> None:
        super().begin(runner, cache, batch_size)
        if self.inner is None:
            return
        assert self._cache is not None
        if self._wrap is not None and self._graph_cache is not None and self._cache is not self._graph_cache:
            # the static draft cache was replaced: the inner drafter's graphs read the old one
            assert self._make_inner is not None
            self.inner = self._make_inner()
            self.inner.enable_graphs(cast("GraphWrap", self._wrap))
        self._graph_cache = self._cache
        self.inner.begin(self.draft_runner, self._cache, batch_size)

    def reorder(self, rows: torch.Tensor) -> None:
        super().reorder(rows)
        if self.inner is not None:
            self.inner.reorder(rows.to(self.draft_runner.adapter.device))

    def _verified(self, request: DraftRequest) -> list[int]:
        """Only the catch-ups' positions are exact; inner draft steps leave partial K/V after the anchor."""
        if self.inner is None:
            return super()._verified(request)
        return list(self._anchor)

    def propose(self, request: DraftRequest) -> Draft:
        if self.inner is None:
            return super().propose(request)
        if self._cache is None:
            raise RuntimeError("HierDraftModelDrafter.propose needs begin() first")
        if not request.drafting:
            return request.draft()
        request.extend(self._catch_up(request))
        if not request.drafting:
            return request.draft()
        marks = [len(log.events) for log in request.costs]
        outer = request.footprint
        request.footprint = draft_footprint(self.inner)
        try:
            self.inner.propose(request)
        finally:
            request.footprint = outer
        for log, mark in zip(request.costs, marks):
            log.events[mark:] = [replace(e, module=nested_module(e.module)) for e in log.events[mark:]]
        return request.draft()

    def _catch_up(self, request: DraftRequest) -> torch.Tensor:
        """:meth:`DraftModelDrafter._catch_up` that also hands the pass's hidden states to the inner drafter."""
        if self.inner is None:
            return super()._catch_up(request)
        assert self._cache is not None and self._seen is not None
        active = request.active
        starts = [min(verified, end - 1) for verified, end in zip(self._verified(request), request.ends)]
        owed = [end - start if on else 0 for start, end, on in zip(starts, request.ends, active)]
        runner = self.draft_runner
        device = runner.adapter.device
        width = max(owed)
        offsets = torch.arange(width, device=device)
        count = torch.tensor(owed, device=device)
        positions = torch.tensor(starts, device=device)[:, None] + offsets
        valid = offsets < count[:, None]
        tokens = request.seq.to(device).gather(1, positions.clamp(max=request.scratch))
        positions = positions.masked_fill(~valid, 0)
        last = (count - 1).clamp(min=0)
        written = positions.masked_fill(~valid, self._seen.shape[1] - 1)
        self._seen.scatter_(1, written, tokens)
        ctx = runner.context(self._cache, positions, valid, trusted=True)
        embedding = runner.embed(tokens.clamp(max=self.draft_vocab - 1), ctx)
        layers = sorted(layer for layer in self.inner.observed_layers if layer > 0)
        hidden, captured = runner.run(embedding, ctx, 1, runner.adapter.num_layers, capture=layers)
        if 0 in self.inner.observed_layers:
            captured[0] = embedding
        self.inner.observe(ExactPass(hidden, captured, ctx), last)
        for b, on in enumerate(active):
            if on:
                if owed[b] > 1:
                    request.costs[b].record_footprint(CATCHUP, owed[b] - 1, starts[b], draft_footprint(self))
                self._done[b] = self._anchor[b] = request.ends[b]
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        return self._logits(hidden[rows, last.to(hidden.device)])

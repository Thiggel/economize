"""The drafter of two-model speculative decoding: a separate draft LM with its own KV cache."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ...decoding.cost import CostKind, LayerFootprint
from ...decoding.graphs import static_cache_class
from ...decoding.protocols import Draft, Drafter, draft_footprint
from ...runtime import CacheSpec
from ...runtime.transfer import device_tensor
from .._drafting import GraphedStep, tree_step_context
from .._drafting.greedy_head import GreedyHead, LogitsGreedyHead, adapter_greedy_head

if TYPE_CHECKING:
    from ...decoding.request import DraftRequest
    from ...runtime import ExactPass, KVCache, LayerRunner
    from .._drafting import StepWrap

__all__ = ["GRAPHED_CATCH_UP", "DraftModelDrafter"]

#: Cost-log kind of the committed tokens a draft LM processes before its first draft of a cycle (an alias of
#: :data:`~economize.decoding.CostKind.DRAFT_CATCHUP`).
CATCHUP = CostKind.DRAFT_CATCHUP
#: The network name of the draft LM's events in the cost log (``CostModel(draft=...)`` prices it).
MODULE = "draft_model"
#: Widest catch-up replayed from a CUDA graph. A row owes one token after a rejection and two after a fully accepted
#: cycle, so with this bound only the prompt (and a row that skipped cycles) catches up eagerly.
GRAPHED_CATCH_UP = 4


class DraftModelDrafter(Drafter):
    """Drafts with a separate LM for a batch of rows.

    Per row the drafter remembers how many positions the draft LM's cache holds (``done``), which token it read at
    each of them and where the row's last catch-up ended (``anchor``): the positions before the anchor hold
    committed tokens, the later ones drafts. Before a row drafts, the drafts it read are compared with the committed
    tokens, and the cache stays valid up to the first draft that differs (the verifier accepts a prefix of the
    drafts; a row that skipped cycles, e.g. because a hybrid's lookup drafted it, may have committed other tokens
    there). The first call of a cycle processes the owed tokens ``valid .. end - 1`` of all rows in one padded pass
    (rows owe one token after a rejection, two after a fully accepted cycle and the prompt in the first cycle) and
    yields the first draft; later calls process one draft token each.

    Cost log: every call records a ``"draft"`` event of one token over layers ``1..L_draft`` of the network
    ``"draft_model"`` (:attr:`footprint`; :attr:`layer_span` is ``(1, 0)``, no layer of the model); the owed
    tokens beyond the first are recorded as a ``"draft_catchup"`` event of the same network before it.

    Draft trees (:class:`~economize.decoding.TreeStepDrafter`, used by the ``dynamic_tree``, ``sequoia`` and
    ``specexec`` draft policies): :meth:`tree_begin` processes the owed tokens before the last one, the policy's root
    step reads the last one, and every :meth:`tree_step` runs the draft LM over a frontier of the tree, whose keys and
    values go to the nodes' slots of the draft LM's own cache. A tree proposal leaves the draft LM's cache valid up to
    the root only, so the next proposal processes the accepted tokens again.

    CUDA graphs (:meth:`enable_graphs`): the one-token draft steps and every catch-up of at most
    :data:`GRAPHED_CATCH_UP` tokens per row are replayed from graphs (one per width); a wider catch-up (the prompt)
    runs eagerly. When the request allows a whole greedy chain at once
    (:meth:`~economize.decoding.DraftRequest.graphed_chain_steps`, ``DecodeConfig.draft_loop_graph``), the catch-up
    and all ``k`` draft steps of a cycle are one graph whose tokens are chosen on the device. The draft LM's cache is
    then the static variant of its cache kind, kept across generations and replaced (dropping the graphs) only when a
    generation needs more positions, and the per-row token record lives in one persistent buffer per batch size.
    A proposal synchronizes with the device once, to find the positions the draft LM's cache still holds.

    Args:
        runner: The layer runner of the draft LM.
        vocab_size: Vocabulary size of the model; draft logits are cut or padded with ``-inf`` to it.

    Attributes:
        clamped_tokens: How many model tokens beyond the draft LM's vocabulary the draft LM read since
            :meth:`begin` (it reads its last token in their place, so the drafts that follow them are poor).
    """

    def __init__(self, runner: LayerRunner, vocab_size: int) -> None:
        self.draft_runner = runner
        self.vocab_size = vocab_size
        self.draft_vocab = runner.adapter.vocab_size
        self.layer_span = (1, 0)
        self.footprint = LayerFootprint(1, runner.adapter.num_layers, MODULE)
        self._cache: KVCache | None = None
        self._done: list[int] = []  # per row, positions the draft LM's cache holds
        self._anchor: list[int] = []  # per row, positions read by catch-ups (committed tokens)
        self._seen: torch.Tensor | None = None  # [B, capacity + 1] token read at each position; last column scratch
        self._clamped: torch.Tensor | None = None  # count of clamped tokens, on the device (no synchronisation)
        self._step_fn = GraphedStep(self._step)
        self._seen_buffers: dict[int, torch.Tensor] = {}  # graph mode: ``_seen`` per batch size
        self._catch_up_fn: Callable[..., Any] | None = None  # graph mode: the graphed catch-up (one graph per width)
        self._chains: dict[int, Callable[..., Any]] = {}  # graph mode: catch-up and k greedy steps, per k

    @property
    def clamped_tokens(self) -> int:
        return 0 if self._clamped is None else int(self._clamped)

    # ---- generation lifecycle ----------------------------------------------------------------------------------
    def enable_graphs(self, wrap: StepWrap) -> bool:
        if static_cache_class(self.draft_runner.adapter.cache_kind) is None:
            return False
        self._step_fn.enable(wrap)
        return True

    def begin(self, runner: LayerRunner, cache: KVCache, batch_size: int) -> None:
        device = self.draft_runner.adapter.device
        self._done = [0] * batch_size
        self._anchor = [0] * batch_size
        if not self._step_fn.enabled:
            self._cache = self.draft_runner.new_cache(cache.capacity, batch_size)
            self._seen = torch.full((batch_size, cache.capacity + 1), -1, dtype=torch.long, device=device)
            self._clamped = torch.zeros((), dtype=torch.long, device=device)
            return
        if self._cache is None or self._cache.capacity < cache.capacity:
            static = static_cache_class(self.draft_runner.adapter.cache_kind)
            assert static is not None
            self._cache = static(CacheSpec(cache.capacity, batch_size, self.draft_runner.adapter.cache_kind))
            self._seen_buffers.clear()
            self._clamped = torch.zeros((), dtype=torch.long, device=device)
            self._reset_graphs()
        else:
            # core types static_cache_class as type[KVCache], and only the static caches have activate
            self._cache.activate(batch_size)  # type: ignore[attr-defined]
        assert self._clamped is not None
        self._clamped.zero_()
        self._seen = self._seen_buffer(batch_size).fill_(-1)

    def _reset_graphs(self) -> None:
        """Drop every graph of the drafter (its cache was replaced)."""
        self._step_fn.reset()
        for graphed in (self._catch_up_fn, *self._chains.values()):
            reset = getattr(graphed, "reset", None)
            if reset is not None:
                reset()

    def _seen_buffer(self, batch_size: int) -> torch.Tensor:
        """Graph mode: the persistent ``_seen`` buffer of ``batch_size`` rows."""
        assert self._cache is not None
        if batch_size not in self._seen_buffers:
            self._seen_buffers[batch_size] = torch.full(
                (batch_size, self._cache.capacity + 1), -1, dtype=torch.long, device=self.draft_runner.adapter.device
            )
        return self._seen_buffers[batch_size]

    def observe(self, exact: ExactPass, columns: torch.Tensor) -> None:
        pass

    def reorder(self, rows: torch.Tensor) -> None:
        if self._cache is None or self._seen is None:
            return
        rows = rows.to(self.draft_runner.adapter.device)
        self._cache.reorder(rows)
        seen = self._seen.index_select(0, rows)
        self._seen = self._seen_buffer(len(rows)).copy_(seen) if self._step_fn.enabled else seen
        order = rows.tolist()
        self._done = [self._done[i] for i in order]
        self._anchor = [self._anchor[i] for i in order]

    # ---- drafting ---------------------------------------------------------------------------------------------
    def propose(self, request: DraftRequest) -> Draft:
        if self._cache is None:
            raise RuntimeError("DraftModelDrafter.propose needs begin() first")
        if not request.drafting:
            return request.draft()
        catch_up = self._plan_catch_up(request)
        graphed = self._step_fn.enabled and catch_up.width <= GRAPHED_CATCH_UP
        steps = request.graphed_chain_steps() if graphed else None
        if steps is not None:
            tokens, top = self._call(self._chain(steps), *catch_up.inputs)
            self._commit_catch_up(request, catch_up)
            request.extend_tokens(tokens, top if request.record_confidence else None)
            self._done = [end + steps - 1 for end in request.ends]
            return request.draft()
        run = self._graphed_catch_up() if graphed else self._catch_up_logits
        logits = self._call(run, *catch_up.inputs)
        self._commit_catch_up(request, catch_up)
        request.extend(logits)
        while request.drafting:
            for b, on in enumerate(request.active):
                if on:  # the step reads the row's last draft, at position ends[b] - 1 + lengths[b]
                    self._done[b] = request.ends[b] + request.lengths[b]
            request.extend(self.step(request.tokens, request.positions, request.valid))
        return request.draft()

    def step(self, tokens: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        return self._step_fn(tokens, positions, valid)

    def _call(self, fn: Callable[..., Any], *inputs: torch.Tensor) -> Any:
        """Run a draft-LM function of tensors (a catch-up or a chain) on inputs on the model's device; a subclass
        that keeps the draft LM elsewhere moves the inputs there and the outputs back."""
        return fn(*inputs)

    def _step(self, tokens: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        return self._run(tokens[:, None], positions[:, None], None if valid is None else valid[:, None])[:, 0]

    # ---- dynamic trees (economize.decoding.tree_search) -------------------------------------------------------
    def supports_tree_steps(self) -> bool:
        """True unless the draft LM has recurrent layers (a tree step covers part of a tree at a time) or a subclass
        changes how a proposal or its catch-up runs (PARD's parallel drafts, a draft LM on another device)."""
        cls = type(self)
        return (not self.draft_runner.has_recurrent_layers and cls.propose is DraftModelDrafter.propose
                and cls._call is DraftModelDrafter._call and cls._catch_up is DraftModelDrafter._catch_up)

    def tree_begin(self, request: DraftRequest) -> None:
        """Process every row's owed tokens except its last one, which the policy's root step reads next."""
        if self._cache is None:
            raise RuntimeError("DraftModelDrafter needs begin() before drafting a tree")
        active = request.active
        starts = [min(verified, end - 1) for verified, end in zip(self._verified(request), request.ends)]
        owed = [end - 1 - start if on else 0 for start, end, on in zip(starts, request.ends, active)]
        width = max(owed, default=0)
        if width > 0:
            device = request.device
            offsets = torch.arange(width, device=device)
            positions = torch.tensor(starts, device=device)[:, None] + offsets
            valid = offsets < torch.tensor(owed, device=device)[:, None]
            tokens = request.seq.gather(1, positions.clamp(max=request.scratch))
            self._advance(tokens, positions.masked_fill(~valid, 0), valid,
                          keep=torch.zeros((len(owed), 1), dtype=torch.long, device=device))
        for b, on in enumerate(active):
            if on:
                if owed[b] > 0:
                    request.costs[b].record_footprint(CATCHUP, owed[b], starts[b], draft_footprint(self))
                self._done[b] = self._anchor[b] = request.ends[b]  # the root step reads position end - 1

    def tree_state(self) -> tuple[torch.Tensor, ...]:
        return ()

    def tree_step(self, tokens: torch.Tensor, parents: torch.Tensor, base: torch.Tensor,
                  *states: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """The draft LM over the frontier of a tree (see :class:`~economize.decoding.TreeStepDrafter`)."""
        assert self._cache is not None
        runner = self.draft_runner
        device = runner.adapter.device
        ctx = tree_step_context(runner, self._cache, parents.to(device), base.to(device), tokens.shape[1])
        hidden, _ = runner.run(runner.embed(tokens.to(device).clamp(max=self.draft_vocab - 1), ctx), ctx, 1,
                               runner.adapter.num_layers)
        return self._logits(hidden), ()

    def _verified(self, request: DraftRequest) -> list[int]:
        """Per row, how many leading positions of the draft LM's cache hold the committed tokens.

        Positions before the row's anchor were read by a catch-up. The drafts read after it are valid up to the first
        one that differs from the committed token at its position.
        """
        assert self._seen is not None
        width = max(done - anchor for done, anchor in zip(self._done, self._anchor))
        if width <= 0:
            return list(self._done)
        device = self._seen.device
        anchor = device_tensor(self._anchor, device)
        positions = anchor[:, None] + torch.arange(width, device=device)
        held = positions < device_tensor(self._done, device)[:, None]
        positions = positions.clamp(max=self._seen.shape[1] - 1)
        committed = request.seq.to(device).gather(1, positions.clamp(max=request.scratch))
        same = (self._seen.gather(1, positions) == committed) & held
        return (anchor + same.long().cumprod(1).sum(1)).tolist()

    def _plan_catch_up(self, request: DraftRequest) -> _CatchUp:
        """The owed tokens of every active row (``valid .. end - 1``), padded to the widest row."""
        active = request.active
        starts = [min(verified, end - 1) for verified, end in zip(self._verified(request), request.ends)]
        owed = [end - start if on else 0 for start, end, on in zip(starts, request.ends, active)]
        width = max(owed)
        device = request.device
        offsets = torch.arange(width, device=device)
        start = device_tensor(starts, device)
        count = device_tensor(owed, device)
        positions = start[:, None] + offsets
        valid = offsets < count[:, None]
        tokens = request.seq.gather(1, positions.clamp(max=request.scratch))
        last = (count - 1).clamp(min=0)[:, None]
        return _CatchUp(starts, owed, width, (tokens, positions.masked_fill(~valid, 0), valid, last))

    def _commit_catch_up(self, request: DraftRequest, catch_up: _CatchUp) -> None:
        """Record the catch-up's cost and move every active row's anchor to its end."""
        for b, owed in enumerate(catch_up.owed):
            if owed:
                if owed > 1:
                    request.costs[b].record_footprint(CATCHUP, owed - 1, catch_up.starts[b], draft_footprint(self))
                self._done[b] = self._anchor[b] = request.ends[b]

    def _catch_up(self, request: DraftRequest) -> torch.Tensor:
        """Process every active row's owed tokens eagerly and return the logits of its first draft ``[B, V]`` (the
        catch-up of :meth:`propose` without graphs, for subclasses that draft the rest of the cycle themselves)."""
        catch_up = self._plan_catch_up(request)
        logits: torch.Tensor = self._call(self._catch_up_logits, *catch_up.inputs)
        self._commit_catch_up(request, catch_up)
        return logits

    def _catch_up_logits(self, tokens: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor,
                         last: torch.Tensor) -> torch.Tensor:
        """Process the owed tokens ``[B, W]`` and return the logits of every row's first draft ``[B, V]``."""
        return self._run(tokens, positions, valid, keep=last)[:, 0]

    def _graphed_catch_up(self) -> Callable[..., Any]:
        """:meth:`_catch_up_logits` replayed from a graph per width."""
        if self._catch_up_fn is None:
            run = weakref.WeakMethod(self._catch_up_logits)  # the decoder's graph pool holds it: no reference cycle
            self._catch_up_fn = self._step_fn.graph(lambda *inputs: run()(*inputs))  # type: ignore[misc]
        return self._catch_up_fn

    def _chain(self, steps: int) -> Callable[..., Any]:
        """The graphed catch-up followed by ``steps - 1`` draft steps, each choosing its token greedily on the
        device: ``(tokens [B, steps], top probabilities [B, steps])``."""
        if steps not in self._chains:
            head = self.greedy_head()
            advance = weakref.WeakMethod(self._advance)  # the decoder's graph pool holds the chain: no reference cycle

            def chain(tokens: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor,
                      last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                position = positions.gather(1, last)
                token, top = head.select(advance()(tokens, positions, valid, last))  # type: ignore[misc]
                drafted, tops = [token], [top]
                for _ in range(steps - 1):
                    position = position + 1
                    token, top = head.select(advance()(token[:, None], position, None))  # type: ignore[misc]
                    drafted.append(token)
                    tops.append(top)
                return torch.stack(drafted, 1), torch.stack(tops, 1)

            self._chains[steps] = self._step_fn.graph(chain)
        return self._chains[steps]

    def greedy_head(self) -> GreedyHead:
        """The greedy choice from the draft LM's final states: the fused LM-head kernel where the draft LM's head
        allows it and its vocabulary fits the model's, else the arg-max of :meth:`_logits`."""
        if self.draft_vocab <= self.vocab_size:
            head = adapter_greedy_head(self.draft_runner.adapter)
            if head is not None:
                return head
        return LogitsGreedyHead(self._logits)

    def _run(self, tokens: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor | None,
             keep: torch.Tensor | None = None) -> torch.Tensor:
        """Draft-LM logits ``[B, S, V]`` (cut or padded to the model's vocabulary) for ``tokens`` ``[B, S]``.

        ``keep`` (``[B, K]`` indices into ``S``) computes the logits of those columns only (``[B, K, V]``): a
        catch-up over a long prompt then never materializes ``S`` rows of vocabulary-wide logits.
        """
        return self._logits(self._advance(tokens, positions, valid, keep))

    def _advance(self, tokens: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor | None,
                 keep: torch.Tensor | None = None) -> torch.Tensor:
        """Read ``tokens`` ``[B, S]`` into the draft LM's cache and return its final states ``[B, S, d]`` (of the
        columns ``keep`` only, ``[B, K, d]``, when given)."""
        assert self._cache is not None and self._seen is not None
        runner = self.draft_runner
        device = runner.adapter.device
        tokens, positions = tokens.to(device), positions.to(device)
        valid = None if valid is None else valid.to(device)
        written = positions if valid is None else positions.masked_fill(~valid, self._seen.shape[1] - 1)
        self._seen.scatter_(1, written, tokens)
        if self.draft_vocab < self.vocab_size and self._clamped is not None:
            beyond = tokens >= self.draft_vocab
            self._clamped += (beyond if valid is None else beyond & valid).sum()
        ctx = runner.context(self._cache, positions, valid, trusted=True)
        hidden, _ = runner.run(runner.embed(tokens.clamp(max=self.draft_vocab - 1), ctx), ctx, 1,
                               runner.adapter.num_layers)
        if keep is not None:
            hidden = hidden.gather(1, keep.to(hidden.device)[..., None].expand(-1, -1, hidden.shape[-1]))
        return hidden

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Float draft-LM logits of final states, cut or padded with ``-inf`` to the model's vocabulary."""
        logits = self.draft_runner.logits(hidden).float()
        if self.draft_vocab > self.vocab_size:
            return logits[..., : self.vocab_size]
        if self.draft_vocab < self.vocab_size:
            return torch.nn.functional.pad(logits, (0, self.vocab_size - self.draft_vocab), value=float("-inf"))
        return logits


@dataclass(frozen=True)
class _CatchUp:
    """The owed tokens of one proposal: per row its first owed position and count, the widest count, and the
    padded inputs ``(tokens [B, W], positions [B, W], valid [B, W], last [B, 1])`` of the catch-up pass."""

    starts: list[int]
    owed: list[int]
    width: int
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

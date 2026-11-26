"""GraphPool: steps that drop their graphs together record the next ones into a fresh memory pool."""

from __future__ import annotations

import gc
import itertools

import pytest
import torch

from economize.runtime import GraphPool
from economize.runtime.graphs import capture


def test_reset_renews_the_pool_of_every_step(monkeypatch) -> None:
    handles = itertools.count()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
    pool = GraphPool()
    steps = [pool.step(lambda x: x + 1), pool.step(lambda x: x * 2)]
    assert [step.pool for step in steps] == [0, 0]
    pool.reset()
    assert [step.pool for step in steps] == [1, 1]
    assert pool.handle == 1


def test_private_steps_keep_their_own_pool_and_are_held_weakly(monkeypatch) -> None:
    handles = itertools.count()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
    pool = GraphPool()
    shared, private = pool.step(lambda x: x + 1), pool.step(lambda x: x * 2, private=True)
    resets: list[str] = []
    monkeypatch.setattr(private, "reset", lambda: resets.append("private"))
    pool.reset()
    assert (shared.pool, private.pool) == (1, None) and resets == ["private"]
    assert pool.steps == [shared] and list(pool.private_steps) == [private]
    monkeypatch.undo()  # monkeypatch holds the patched step
    del private
    gc.collect()
    assert not list(pool.private_steps)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_resetting_a_private_step_keeps_the_shared_graphs() -> None:
    """Dropping a private step's graphs (an LRU eviction) while the shared pool's graphs keep replaying."""
    x = torch.randn(64, 64, device="cuda")
    pool = GraphPool(x.device)
    shared = pool.step(lambda t: t @ t + 1)
    expected = x @ x + 1
    for _ in range(3):
        shared(x)
    for round_ in range(4):
        private = pool.step(lambda t, r=round_: t * r - 1, private=True)
        for _ in range(3):
            out = private(x)
        assert private.num_graphs == 1 and torch.equal(out, x * round_ - 1)
        private.reset()
        assert torch.allclose(shared(x), expected)
    assert pool.num_graphs == 1


def test_disabled_pool_runs_eagerly() -> None:
    pool = GraphPool(enabled=False)
    step = pool.step(lambda x: x + 1)
    assert pool.handle is None and not step.enabled
    assert torch.equal(step(torch.zeros(2)), torch.ones(2))
    pool.reset()
    assert pool.num_graphs == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_recapture_while_an_old_output_is_alive() -> None:
    """A caller that holds a replay output across a reset (a cache rebuild) keeps the old pool alive; torch then
    refuses a capture into that pool (``use_count > 0`` assertion), so the steps must record into a new one."""
    x = torch.randn(64, 64, device="cuda")
    pool = GraphPool(x.device)
    step = pool.step(lambda a: (a @ a).relu(), warmup=1)
    step(x)
    kept = step(x)  # captured: lives in the pool
    assert pool.num_graphs == 1
    pool.reset()
    step(x)
    again = step(x)  # recaptured
    torch.cuda.synchronize()
    assert pool.num_graphs == 1
    torch.testing.assert_close(again, (x @ x).relu())
    torch.testing.assert_close(kept, again)


class _FakeCapture:
    """Stands in for ``torch.cuda.graph``: records whether the garbage collector ran while ``fn`` was recorded."""

    def __init__(self, log: list, fail: bool) -> None:
        self.log, self.fail = log, fail

    def __call__(self, graph, pool=None, stream=None, capture_error_mode="global") -> _FakeCapture:
        self.log.append(("pool", pool, capture_error_mode))
        return self

    def __enter__(self) -> None:
        self.log.append(("enter", gc.isenabled()))

    def __exit__(self, *exc) -> None:
        self.log.append(("exit", gc.isenabled()))
        if self.fail:
            raise RuntimeError("capture invalidated")


@pytest.mark.parametrize("fail", [False, True])
def test_capture_turns_the_collector_off_and_syncs(monkeypatch, fail: bool) -> None:
    """Every capture (the decoder's and KnapSpec's latency timer, xb31_tune_ks) records with the garbage collector
    off: a collection during a capture can free CUDA memory of dead objects and invalidate it. A failed capture is
    followed by a synchronization before an eager fallback runs."""
    log: list = []
    monkeypatch.setattr(torch.cuda, "graph", _FakeCapture(log, fail))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: log.append(("sync",)))
    assert gc.isenabled()
    if fail:
        with pytest.raises(RuntimeError, match="invalidated"):
            capture(object(), lambda: log.append(("fn", gc.isenabled())), torch.device("cpu"), pool=7)
    else:
        assert capture(object(), lambda: 5, torch.device("cpu"), pool=7) == 5
    assert gc.isenabled()
    assert log[0] == ("sync",) and ("pool", 7, "global") in log
    assert ("enter", False) in log and ("exit", False) in log
    assert (log[-1] == ("sync",)) == fail


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_warmup_runs_on_the_current_stream_and_reset_waits_for_replays() -> None:
    """Warm-up calls run on the caller's stream (a side stream let the allocator reuse a warm-up output under the
    caller's kernels: KnapSpec on Gemma 4 died with an illegal memory access), and :meth:`StaticStep.reset`
    synchronizes the device before it destroys graphs that may still replay."""
    from economize.runtime import StaticStep

    streams: list[torch.cuda.Stream] = []

    def fn(x: torch.Tensor) -> torch.Tensor:
        streams.append(torch.cuda.current_stream())
        return x * 2

    step = StaticStep(fn, warmup=2)
    x = torch.ones(4, device="cuda")
    for _ in range(4):
        torch.testing.assert_close(step(x), x * 2)
    assert step.num_graphs == 1
    assert streams[:2] == [torch.cuda.current_stream()] * 2, "a warm-up call ran on another stream"
    synced: list[torch.device] = []
    real = torch.cuda.synchronize
    torch.cuda.synchronize = lambda device=None: (synced.append(device), real(device))[1]
    try:
        step.reset()
    finally:
        torch.cuda.synchronize = real
    assert synced and step.num_graphs == 0

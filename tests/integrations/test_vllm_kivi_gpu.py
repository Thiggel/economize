"""KIVI's kernels on vLLM's compact cache (:mod:`economize.backends.vllm.kivi.kernels`) against the torch
definition in :mod:`economize.backends.vllm.kivi._reference`.

A small engine drives one attention layer the way vLLM's V2 runner does: requests with shuffled pages and ring rows,
prompt passes (alone and mixed with decoding), decoding and speculative verification passes with random acceptance,
self-drafter passes that must not quantize, padded rows, a ring row that a finished request hands to a new one, and
pages that start with random bytes (vLLM never clears its cache). After every pass:

* the frontier state is :func:`~economize.backends.vllm.kivi._reference.frontiers` of the pass;
* every byte of the cache is either the reference encoding of a token below its frontiers (bitwise, so the Triton
  quantizer is economize's HF :func:`~economize.techniques.kv_quant.kivi.quantize`) or the byte it held before;
* the ring holds the full-precision keys and values of every position at or above the value frontier;
* the attention output is causal attention over the keys and values KIVI makes visible (dequantized below the
  frontiers, full precision above and for the pass's own tokens), with GQA, sinks and a soft cap, through both the
  per-request and the tile-mapped launches; padded rows are left untouched.

CUDA graph replay of a pass gives the same cache, ring, state and output as the eager launch. Needs a CUDA device and
triton; no vLLM.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
    pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="needs triton"),
]

DEVICE = "cuda"
SENTINEL = 7.0
#: The backend launches the tile-mapped attention for batches with a query longer than this (backend.py).
MAPPED_ABOVE = 64


@dataclass(frozen=True)
class Case:
    bits: int
    dtype: torch.dtype
    dim: int
    group: int
    residual: int
    page: int
    kv_heads: int
    q_heads: int
    spec: int = 0  # speculative tokens per verification pass
    extras: bool = False  # sinks and a soft cap

    def __str__(self) -> str:
        dtype = str(self.dtype).removeprefix("torch.")
        return (f"b{self.bits}-{dtype}-d{self.dim}-g{self.group}-r{self.residual}-p{self.page}-h{self.q_heads}x"
                f"{self.kv_heads}-k{self.spec}" + ("-sinks" if self.extras else ""))


CASES = [
    Case(2, torch.bfloat16, 64, 32, 64, 32, 2, 4),
    Case(4, torch.bfloat16, 128, 32, 32, 32, 2, 8, extras=True),
    Case(8, torch.bfloat16, 64, 16, 48, 16, 4, 4, spec=2),
    Case(4, torch.bfloat16, 64, 16, 16, 16, 2, 4, spec=4),  # a ring of R + 10 slots over residuals of 16
    Case(2, torch.float16, 128, 64, 128, 64, 1, 4, spec=3, extras=True),
    Case(4, torch.float32, 64, 32, 64, 64, 2, 4, extras=True),
    Case(8, torch.float32, 32, 64, 64, 64, 2, 2, spec=2),  # value groups of the whole head (32 % 64 != 0)
    Case(4, torch.bfloat16, 256, 32, 32, 32, 1, 2),
]


class Engine:
    """One KIVI layer driven the way vLLM drives it (a test harness without the engine): the paged cache, the ring,
    the frontier state, the keys and values every request has committed, and the bytes the cache must hold."""

    def __init__(self, case: Case, requests: int, rows: int, max_len: int, seed: int) -> None:
        from economize.backends.vllm.kivi.layout import KIVISettings, cell_layout

        self.case, self.rows, self.max_len = case, rows, max_len
        settings = KIVISettings(case.bits, case.group, case.residual, speculative_tokens=case.spec)
        self.layout = cell_layout(case.dim, case.dtype, settings)
        self.ring_len = settings.ring
        self.scale = 1 / math.sqrt(case.dim)
        self.gen = torch.Generator(device=DEVICE).manual_seed(seed)
        self.cpu = torch.Generator().manual_seed(seed)
        heads, dim, size = case.kv_heads, case.dim, self.layout.size
        per = -(-max_len // case.page)
        total = requests * per + 2
        order = torch.randperm(total, generator=self.cpu).to(torch.int32)
        self.table = order[:requests * per].view(requests, per).to(DEVICE)
        self.spare = order[requests * per:].to(DEVICE)  # pages of no request (the padded rows point here)
        raw = torch.randint(0, 256, (total, heads, case.page, size), generator=self.gen, device=DEVICE,
                            dtype=torch.uint8)
        self.cache = raw.view(case.dtype)
        self.expect = raw.clone()
        self.ring = (torch.randn(rows, heads, self.ring_len, 2, dim, generator=self.gen, device=DEVICE) * 100).to(
            case.dtype)
        self.state = torch.randint(0, 4096, (rows, heads, 2), generator=self.gen, device=DEVICE, dtype=torch.int32)
        self.keys = torch.zeros(requests, max_len, heads, dim, dtype=case.dtype, device=DEVICE)
        self.values = torch.zeros_like(self.keys)
        self.offset = torch.randn(heads, dim, generator=self.gen, device=DEVICE) * 3  # KIVI's per-channel outliers
        self.sinks = torch.randn(case.q_heads, generator=self.gen, device=DEVICE) if case.extras else None
        self.softcap = 20.0 if case.extras else None
        self.row: dict[int, int] = {}
        self.free = torch.randperm(rows, generator=self.cpu).tolist()
        g, ka, aux = case.group, self.layout.key_aux, self.layout.aux_size
        self.aux_mask = torch.zeros(g * ka * aux, dtype=torch.bool, device=DEVICE)
        self.aux_mask[:2 * dim * aux] = True  # a group's 2D scale and zero entries, spread over its cells
        self.aux_mask = self.aux_mask.view(g, ka * aux)

    def admit(self, request: int, row: int | None = None) -> None:
        row = self.free.pop() if row is None else row
        if row in self.free:
            self.free.remove(row)
        self.row[request] = row

    def release(self, request: int) -> int:
        row = self.row.pop(request)
        self.free.append(row)
        return row

    def _slots(self, request: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(n, device=DEVICE)
        return self.table[request][t // self.case.page].long(), t % self.case.page

    def _expect_cells(self, request: int, seq: int, kf: int, vf: int) -> None:
        """Write the reference cells of the request's tokens below ``(kf, vf)`` into :attr:`expect`."""
        from economize.backends.vllm.kivi._reference import encode

        lay = self.layout
        want = encode(self.keys[request, :seq], self.values[request, :seq], kf, vf, lay)
        mask = torch.zeros(seq, lay.size, dtype=torch.bool, device=DEVICE)
        mask[:kf, lay.off_kc:lay.off_vc] = True
        mask[:vf, lay.off_vc:lay.off_ka] = True
        for s0 in range(0, kf, lay.group_size):
            mask[s0:s0 + lay.group_size, lay.off_ka:lay.end] = self.aux_mask
        pages, slots = self._slots(request, seq)
        held = self.expect[pages, :, slots]
        self.expect[pages, :, slots] = torch.where(mask[:, None], want.transpose(0, 1), held)

    def reference(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, kq: int, vq: int,
                  ctx: int) -> torch.Tensor:
        """Causal attention (float64) of ``query`` ``[q, Hq, D]`` over the keys and values KIVI shows: dequantized
        below ``kq`` / ``vq``, full precision above."""
        from economize.backends.vllm.kivi._reference import visible

        k, v = visible(keys, values, kq, vq, self.layout)
        groups = self.case.q_heads // self.case.kv_heads
        k = k.double().repeat_interleave(groups, 1)
        v = v.double().repeat_interleave(groups, 1)
        s = torch.einsum("qhd,khd->hqk", query.double(), k) * self.scale
        if self.softcap:
            s = self.softcap * torch.tanh(s / self.softcap)
        n, q = keys.shape[0], query.shape[0]
        causal = torch.arange(n, device=DEVICE)[None, :] <= ctx + torch.arange(q, device=DEVICE)[:, None]
        s = torch.where(causal, s, torch.tensor(float("-inf"), dtype=s.dtype, device=DEVICE))
        if self.sinks is not None:
            s = torch.cat([s, self.sinks.double()[:, None, None].expand(-1, q, 1)], dim=-1)
        return torch.einsum("hqk,khd->qhd", s.softmax(-1)[..., :n], v)

    def step(self, batch: list[tuple[int, int, int]], quantize: bool = True, pad: int = 0) -> dict:
        """One pass over ``batch`` (``(request, tokens before the pass, queries)`` per row) and ``pad`` padded
        rows; checks the pass and returns its inputs and output."""
        from economize.backends.vllm.kivi._reference import frontiers
        from economize.backends.vllm.kivi.kernels import kivi_attention, update_cache

        case, lay = self.case, self.layout
        heads, dim, dtype = case.kv_heads, case.dim, case.dtype
        pads = [(1, 5) if i % 2 == 0 else (0, 0) for i in range(pad)]  # (queries, seq) of padded rows
        qlens = [q for _, _, q in batch] + [q for q, _ in pads]
        seqs = [c + q for _, c, q in batch] + [s for _, s in pads]
        starts = np.concatenate([[0], np.cumsum(qlens)]).astype(np.int64)
        tokens = int(starts[-1])
        key = (torch.randn(tokens, heads, dim, generator=self.gen, device=DEVICE) + self.offset).to(dtype)
        value = torch.randn(tokens, heads, dim, generator=self.gen, device=DEVICE).to(dtype)
        query = torch.randn(tokens, case.q_heads, dim, generator=self.gen, device=DEVICE).to(dtype)
        qsl = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
        seq_lens = torch.tensor(seqs, dtype=torch.int32, device=DEVICE)
        req_idx = torch.full((self.rows,), -1, dtype=torch.int32, device=DEVICE)
        req_idx[:len(batch)] = torch.tensor([self.row[r] for r, _, _ in batch], dtype=torch.int32)
        spare = self.spare[:1].repeat(self.table.shape[1])
        block_table = torch.stack([self.table[r] for r, _, _ in batch] + [spare] * pad)
        state_before = self.state.clone()

        update_cache(key, value, self.cache, lay, case.residual, self.ring, self.state, req_idx, block_table, qsl,
                     seq_lens, quantize)
        out = torch.full((tokens, case.q_heads, dim), SENTINEL, dtype=dtype, device=DEVICE)
        mapped = max(qlens) > MAPPED_ABOVE
        kivi_attention(query, key, value, self.cache, lay, self.ring, self.state, req_idx, block_table, qsl,
                       seq_lens, max(qlens), self.max_len, self.scale, out,
                       query_lens=np.asarray(qlens) if mapped else None, softcap=self.softcap, sinks=self.sinks)

        tol = 1e-4 if dtype == torch.float32 else 3e-2
        for i, (r, c, q) in enumerate(batch):
            seq, row, start = c + q, self.row[r], int(starts[i])
            keys, values = self.keys[r, :seq].clone(), self.values[r, :seq].clone()
            keys[c:], values[c:] = key[start:start + q], value[start:start + q]
            if quantize:
                self.keys[r, c:seq], self.values[r, c:seq] = keys[c:], values[c:]
                kf, vf = frontiers(seq if c == 0 else c, case.residual)
                assert self.state[row].tolist() == [[kf, vf]] * heads, f"request {r}: state {self.state[row]}"
                self._expect_cells(r, seq, kf, vf)
            kf, vf = (int(x) for x in self.state[row, 0])
            # the ring holds every position the attention may read from it
            pos = torch.arange(vf, seq, device=DEVICE) % self.ring_len
            assert torch.equal(self.ring[row][:, pos, 0], keys[vf:].transpose(0, 1)), f"request {r}: ring keys"
            assert torch.equal(self.ring[row][:, pos, 1], values[vf:].transpose(0, 1)), f"request {r}: ring values"
            want = self.reference(query[start:start + q], keys, values, min(kf, c), min(vf, c), c)
            torch.testing.assert_close(out[start:start + q].double(), want, atol=tol, rtol=tol,
                                       msg=lambda m, r=r: f"request {r}: {m}")
        if not quantize:
            assert torch.equal(self.state, state_before), "a drafter pass moved the frontiers"
        changed = (self.cache.view(torch.uint8) != self.expect).nonzero()
        assert changed.numel() == 0, f"cache bytes [page, head, slot, byte] off the reference: {changed[:8].tolist()}"
        assert torch.all(out[int(starts[len(batch)]):] == SENTINEL), "a padded row was written"
        return {"key": key, "value": value, "query": query, "qsl": qsl, "seq_lens": seq_lens, "req_idx": req_idx,
                "block_table": block_table, "out": out, "max_query_len": max(qlens)}


def _accept(gen: torch.Generator, spec: int) -> int:
    """Tokens a verification pass commits (accepted drafts and the bonus token)."""
    return 1 + int(torch.randint(0, spec + 1, (1,), generator=gen))


@pytest.mark.parametrize("case", CASES, ids=str)
def test_engine_matches_the_reference(case: Case) -> None:
    """Prompts, decoding / verification, drafter passes, a reused ring row and a late prompt joining decodes."""
    r_len, k, g = case.residual, case.spec, case.group
    prompts = {0: 2 * r_len - 3, 1: 7, 2: r_len, 3: 40, 4: 3 * r_len + g - 1 + MAPPED_ABOVE}
    steps = 24
    max_len = max(prompts.values()) + (steps + 2) * (1 + k) + k + 1
    engine = Engine(case, requests=5, rows=8, max_len=max_len, seed=case.bits * 31 + case.dim)
    gen = torch.Generator().manual_seed(case.dim + case.spec)
    committed: dict[int, int] = {}
    for r in (0, 1, 2):
        engine.admit(r)
    engine.step([(r, 0, prompts[r]) for r in (0, 1, 2)], pad=1)
    committed.update({r: prompts[r] for r in (0, 1, 2)})
    for step in range(steps):
        joining: list[tuple[int, int, int]] = []
        if step == 4:  # request 1 finishes; request 3 takes its ring row
            engine.admit(3, row=engine.release(1))
            del committed[1]
            joining = [(3, 0, prompts[3])]
        if step == 10:
            engine.admit(4)
            joining = [(4, 0, prompts[4])]
        active = sorted(committed)
        if k:  # a self-drafter's pass: it writes the ring and must not quantize
            engine.step([(r, committed[r], k) for r in active], quantize=False, pad=step % 2)
        rows = [(r, committed[r], 1 + k) for r in active]
        engine.step(joining + rows if step == 10 else rows + joining, pad=2 if step % 3 == 0 else 0)
        for r in active:
            committed[r] += _accept(gen, k)
        committed.update({r: q for r, _, q in joining})
    # the decoding requests crossed key and value frontiers
    assert engine.state[engine.row[0], 0, 0] >= 2 * r_len
    assert engine.state[engine.row[0], 0, 1] > r_len


@pytest.mark.parametrize("case", [CASES[1], CASES[2], CASES[5]], ids=str)
def test_cuda_graph_replay_matches_eager(case: Case) -> None:
    """A decoding / verification pass captured once (as vLLM captures its decode batch) and replayed as the
    frontiers move gives the eager pass's cache, ring, state and output."""
    from economize.backends.vllm.kivi.kernels import kivi_attention, update_cache

    k, r_len = case.spec, case.residual
    steps = 2 * r_len // (1 + k) + 4
    prompts = [2 * r_len - 2, r_len + 5, 3]
    max_len = max(prompts) + (steps + 2) * (1 + k) + 1
    engine = Engine(case, requests=3, rows=6, max_len=max_len, seed=11)
    gen = torch.Generator().manual_seed(3)
    for r in range(3):
        engine.admit(r)
    engine.step([(r, 0, n) for r, n in enumerate(prompts)])
    committed = dict(enumerate(prompts))

    def batch() -> list[tuple[int, int, int]]:
        return [(r, committed[r], 1 + k) for r in range(3)]

    def advance() -> None:
        for r in range(3):
            committed[r] += _accept(gen, k)

    engine.step(batch(), pad=1)  # compiles the decoding kernels before the capture
    advance()
    cache, ring, state = engine.cache.clone(), engine.ring.clone(), engine.state.clone()
    template = engine.step(batch(), pad=1)
    static = {name: t.clone() for name, t in template.items() if isinstance(t, torch.Tensor)}
    static["out"].fill_(SENTINEL)
    lay = engine.layout
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update_cache(static["key"], static["value"], cache, lay, r_len, ring, state, static["req_idx"],
                     static["block_table"], static["qsl"], static["seq_lens"], True)
        kivi_attention(static["query"], static["key"], static["value"], cache, lay, ring, state, static["req_idx"],
                       static["block_table"], static["qsl"], static["seq_lens"], template["max_query_len"],
                       engine.max_len, engine.scale, static["out"], softcap=engine.softcap, sinks=engine.sinks)
    # the graph copy is one pass behind the engine: replay the template pass, then follow the engine
    for name in ("key", "value", "query", "seq_lens"):
        static[name].copy_(template[name])
    graph.replay()
    advance()
    for _ in range(steps):
        assert torch.equal(cache.view(torch.uint8), engine.cache.view(torch.uint8))
        assert torch.equal(ring, engine.ring) and torch.equal(state, engine.state)
        assert torch.equal(static["out"], template["out"])
        template = engine.step(batch(), pad=1)
        for name in ("key", "value", "query", "seq_lens"):
            static[name].copy_(template[name])
        graph.replay()
        advance()
    torch.cuda.synchronize()
    assert torch.equal(cache.view(torch.uint8), engine.cache.view(torch.uint8))
    assert torch.equal(ring, engine.ring) and torch.equal(state, engine.state)
    assert torch.equal(static["out"], template["out"])
    assert engine.state[engine.row[0], 0, 0] > 0


def test_kernels_refuse_caches_that_do_not_fit() -> None:
    from economize.backends.vllm.kivi.kernels import update_cache
    from economize.backends.vllm.kivi.layout import KIVISettings, cell_layout
    from economize.errors import ConfigError

    lay = cell_layout(64, torch.bfloat16, KIVISettings(4, 32, 64))
    key = torch.zeros(1, 1, 64, dtype=torch.bfloat16, device=DEVICE)
    ring = torch.zeros(2, 1, 66, 2, 64, dtype=torch.bfloat16, device=DEVICE)
    state = torch.zeros(2, 1, 2, dtype=torch.int32, device=DEVICE)
    ints = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    args = (ring, state, ints, ints.view(1, 2), ints, ints[:1])
    with pytest.raises(ConfigError, match="bytes"):  # a 16-bit cell of 2D elements
        update_cache(key, key, torch.zeros(4, 1, 32, 128, dtype=torch.bfloat16, device=DEVICE), lay, 64, *args, True)
    with pytest.raises(ConfigError, match="whole key groups"):
        update_cache(key, key, torch.zeros(4, 1, 16, lay.size // 2, dtype=torch.bfloat16, device=DEVICE), lay, 64,
                     *args, True)
    with pytest.raises(ConfigError, match="ring"):
        update_cache(key, key, torch.zeros(4, 1, 32, lay.size // 2, dtype=torch.bfloat16, device=DEVICE), lay, 64,
                     ring[:, :, :, :, :32], state, ints, ints.view(1, 2), ints, ints[:1], True)

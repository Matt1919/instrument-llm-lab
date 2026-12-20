"""Causal tiles for independent prompts, paged reads for continuing rows."""

import torch
import triton
import triton.language as tl
from paged_gqa import _attend

from .layout import TILE, WIDTH, COLS


@triton.jit(do_not_specialize=["N"])
def _store(K, V, Address, Keys, Values, N, BLOCK: tl.constexpr):
    # A negative address marks padding, even when all pages are occupied.
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Address + token, token < N, -1)
    col = tl.arange(0, 256)
    index = token[:, None] * 256 + col[None, :]
    target = slot[:, None] * 256 + col[None, :]
    valid = slot[:, None] >= 0
    k = tl.load(K + index, valid, 0.0)
    v = tl.load(V + index, valid, 0.0)
    tl.store(Keys + target, k, valid)
    tl.store(Values + target, v, valid)


@triton.jit
def _prompt(Q, K, V, Tiles, Output, BM: tl.constexpr, BN: tl.constexpr):
    # One row in Tiles per live query block. Both query and KV use row-local offsets.
    tile = tl.program_id(0)
    head = tl.program_id(1)
    base = tl.load(Tiles + tile * 3)
    n = tl.load(Tiles + tile * 3 + 1)
    start = tl.load(Tiles + tile * 3 + 2)
    if n == 0:
        return
    i = start + tl.arange(0, BM)
    d = tl.arange(0, 128)
    qoff = ((base + i) * 12 + head)[:, None] * 128 + d[None, :]
    q = tl.load(Q + qoff, i[:, None] < n, 0.0)
    m = tl.full([BM], -float("inf"), tl.float32)
    z = tl.full([BM], 0.0, tl.float32)
    acc = tl.full([BM, 128], 0.0, tl.float32)
    for block in range(0, start + BM, BN):
        j = block + tl.arange(0, BN)
        kv = ((base + j) * 2 + head // 6)[:, None] * 128 + d[None, :]
        k = tl.load(K + kv, j[:, None] < n, 0.0)
        v = tl.load(V + kv, j[:, None] < n, 0.0)
        logits = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 11.313708498984761)
        logits = tl.where(j[None, :] <= i[:, None], logits, -float("inf"))
        top = tl.maximum(m, tl.max(logits, axis=1))
        a = tl.exp2(m - top)
        p = tl.exp2(logits - top[:, None])
        z = z * a + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.float16), v, acc * a[:, None])
        m = top
    tl.store(Output + qoff, acc / z[:, None], i[:, None] < n)


def write(k, v, slots, keys, values):
    _store[(triton.cdiv(k.size(0), 4),)](
        k, v, slots, keys, values, k.size(0), BLOCK=4, num_warps=4
    )


def attend(q, k, v, keys, values, state):
    out = torch.zeros_like(q)
    _prompt[(state.tiles.size(0), 12)](
        q, k, v, state.tiles, out, BM=TILE, BN=64, num_warps=4, num_stages=2
    )
    # The one-pass kernel returns immediately for length-zero rows. It writes
    # only the leading continuation queries. Partial buffers are unused here.
    _attend[(WIDTH * 2, 1)](
        q,
        keys,
        values,
        state.pages,
        state.lengths,
        out,
        out,
        out,
        COLS,
        SPLITS=1,
        TILE=64,
        num_warps=4,
    )
    return out

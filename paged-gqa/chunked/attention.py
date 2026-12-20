"""Each tile owns a query segment. Prefix positions index the request's KV pages."""

import torch
import triton
import triton.language as tl
from paged_gqa import _attend
from mixed.layout import WIDTH, COLS, TILE


@triton.jit
def _chunk(
    Q,
    K,
    V,
    CacheK,
    CacheV,
    Maps,
    Spans,
    Out,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STRIDE: tl.constexpr,
):
    tile = tl.program_id(0) * 5
    head = tl.program_id(1)
    n = tl.load(Spans + tile + 1)
    if n == 0:
        return
    base = tl.load(Spans + tile)
    begin = tl.load(Spans + tile + 2)
    prefix = tl.load(Spans + tile + 3)
    row = tl.load(Spans + tile + 4)
    i = begin + tl.arange(0, BM)
    d = tl.arange(0, 128)
    qi = ((base + i) * 12 + head)[:, None] * 128 + d[None, :]
    q = tl.load(Q + qi, i[:, None] < n, 0.0)
    maximum = tl.full([BM], -float("inf"), tl.float32)
    denom = tl.full([BM], 0.0, tl.float32)
    acc = tl.full([BM, 128], 0.0, tl.float32)
    stop = prefix + tl.minimum(n, begin + BM)
    for start in range(0, stop, BN):
        j = start + tl.arange(0, BN)
        if prefix == 0:
            ptr = ((base + j) * 2 + head // 6)[:, None] * 128 + d[None, :]
            k = tl.load(K + ptr, j[:, None] < n, 0.0)
            v = tl.load(V + ptr, j[:, None] < n, 0.0)
        else:
            page = tl.load(Maps + row * STRIDE + j // 16, j < stop, 0)
            slot = page * 16 + j % 16
            ptr = (slot * 2 + head // 6)[:, None] * 128 + d[None, :]
            k = tl.load(CacheK + ptr, j[:, None] < stop, 0.0)
            v = tl.load(CacheV + ptr, j[:, None] < stop, 0.0)
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 11.313708498984761)
        scores = tl.where(j[None, :] <= prefix + i[:, None], scores, -float("inf"))
        top = tl.maximum(maximum, tl.max(scores, axis=1))
        scale = tl.exp2(maximum - top)
        probs = tl.exp2(scores - top[:, None])
        denom = denom * scale + tl.sum(probs, axis=1)
        acc = tl.dot(probs.to(tl.float16), v, acc * scale[:, None])
        maximum = top
    tl.store(Out + qi, acc / denom[:, None], i[:, None] < n)


def attend(q, k, v, keys, values, state):
    out = torch.zeros_like(q)
    _chunk[(state.tiles.size(0), 12)](
        q,
        k,
        v,
        keys,
        values,
        state.pages,
        state.tiles,
        out,
        BM=TILE,
        BN=64,
        STRIDE=COLS,
        num_warps=4,
        num_stages=2,
    )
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

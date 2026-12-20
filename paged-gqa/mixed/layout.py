"""A token-major batch, with continuing streams first. The allocator owns all addresses."""

from dataclasses import dataclass
from itertools import accumulate

WIDTH = 4
CONTEXT = 2048
PAGE = 16
COLS = CONTEXT // PAGE
TILE = 64
CAPS = (*range(64, 321, 32), *range(384, 1089, 64))


def capacity(n):
    if not 1 <= n <= WIDTH * CONTEXT:
        raise ValueError("bad input width")
    # Keep the fallback metadata aligned too, so rare lengths do not trigger
    # new pointer-alignment specialisations during a live request.
    return next((c for c in CAPS if c >= n), (n + 31) // 32 * 32)


def tiles(cap):
    # Rounding up each segment separately costs at most three extra tiles.
    return (cap + TILE - 1) // TILE + WIDTH - 1


@dataclass
class Layout:
    keys: list
    decodes: int
    real: int
    cap: int
    values: list


def pack(table, old, fresh, cap=None):
    keys = [*old, *fresh]
    sizes = list(map(len, fresh.values()))
    if not sizes or min(sizes) < 1 or max(sizes) > CONTEXT or len(keys) > WIDTH:
        raise ValueError("invalid prompt batch")
    if any(k in table.length for k in fresh) or any(
        not 0 < table.length.get(k, 0) < CONTEXT for k in old
    ):
        raise ValueError("invalid sequence state")
    d = len(old)
    total = d + sum(sizes)
    cap = capacity(total) if cap is None else cap
    if not total <= cap <= WIDTH * CONTEXT:
        raise ValueError("invalid capacity")
    pos = [table.length[k] for k in old]
    required = sum((n + PAGE - 1) // PAGE for n in sizes) + sum(
        n % PAGE == 0 for n in pos
    )
    if required > len(table.free):
        raise MemoryError("KV pages exhausted")
    tokens = list(old.values())
    writes = [table.append(k, 1)[0] for k in old]
    lengths = [n + 1 for n in pos] + [0] * (WIDTH - d)
    pages = []
    for k in old:
        blocks = table.blocks[k]
        pages.extend(blocks)
        pages.extend([0] * (COLS - len(blocks)))
    pages.extend([0] * ((WIDTH - d) * COLS))
    last = (
        list(range(d))
        + [d + x - 1 for x in accumulate(sizes)]
        + [0] * (WIDTH - len(keys))
    )
    segments = []
    offset = d
    for k, ids in fresh.items():
        count = len(ids)
        tokens.extend(ids)
        pos.extend(range(count))
        writes.extend(table.append(k, count))
        for start in range(0, count, TILE):
            segments.extend((offset, count, start))
        offset += count
    segments.extend([0] * (3 * tiles(cap) - len(segments)))
    pad = cap - total
    values = (
        tokens
        + [0] * pad
        + pos
        + [0] * pad
        + writes
        + [-1] * pad
        + last
        + lengths
        + pages
        + segments
    )
    return Layout(keys, d, total, cap, values)

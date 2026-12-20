"""Plan one step. The page allocator is the only source of partial progress."""

from mixed.layout import CAPS as SHORT, WIDTH, PAGE, COLS, TILE, CONTEXT, Layout, tiles

BUDGET = 896
CAPS = (*SHORT, 1280, 1472, 1600, 1728, 1792, 1920, 2048)


def select(table, prompts, decoding, budget=BUDGET):
    if not prompts or decoding + len(prompts) > WIDTH or not WIDTH <= budget <= CONTEXT:
        raise ValueError("invalid batch or token budget")
    offsets = {k: table.length.get(k, 0) for k in prompts}
    remaining = {k: len(ids) - offsets[k] for k, ids in prompts.items()}
    if min(remaining.values()) <= 0 or max(map(len, prompts.values())) > CONTEXT:
        raise ValueError("invalid prompt length")
    if not decoding and (len(prompts) == 1 or sum(remaining.values()) <= SHORT[-1]):
        return {k: ids[offsets[k] :] for k, ids in prompts.items()}
    # Reserve progress for the oldest pending request, even under continuous arrivals.
    space = budget - decoding
    oldest = next(iter(prompts))
    take = {oldest: min(space, TILE, remaining[oldest])}
    space -= take[oldest]
    for k in sorted(prompts, key=remaining.get):
        if not space:
            break
        count = min(remaining[k] - take.get(k, 0), space)
        take[k] = take.get(k, 0) + count
        space -= count
    return {k: prompts[k][offsets[k] : offsets[k] + n] for k, n in take.items() if n}


def pack(table, old, pieces, cap=None):
    keys = [*old, *pieces]
    if not pieces or len(keys) > WIDTH or len(set(keys)) != len(keys):
        raise ValueError("invalid rows")
    starts = [table.length.get(k, 0) for k in keys]
    sizes = [1] * len(old) + list(map(len, pieces.values()))
    total = sum(sizes)
    if (
        min(sizes) <= 0
        or any(s + n > CONTEXT for s, n in zip(starts, sizes))
        or any(s == 0 for s in starts[: len(old)])
    ):
        raise ValueError("invalid history")
    if cap is None:
        cap = next((c for c in CAPS if c >= total), 0)
    if not total <= cap <= CONTEXT:
        raise ValueError("invalid capacity")
    required = sum(
        (s + n + PAGE - 1) // PAGE - (s + PAGE - 1) // PAGE
        for s, n in zip(starts, sizes)
    )
    if required > len(table.free):
        raise MemoryError("KV pages exhausted")
    tokens, pos, writes, last, lengths, pages, spans = [], [], [], [], [], [], []
    for row, (key, start, n) in enumerate(zip(keys, starts, sizes, strict=True)):
        base = len(tokens)
        if key in old:
            tokens.append(old[key])
            lengths.append(start + 1)
        else:
            tokens.extend(pieces[key])
            for offset in range(0, n, TILE):
                spans.extend((base, n, offset, start, row))
        pos.extend(range(start, start + n))
        writes.extend(table.append(key, n))
        blocks = table.blocks[key]
        pages.extend(blocks)
        pages.extend([0] * (COLS - len(blocks)))
        last.append(base + n - 1)
    pad = cap - total
    values = (
        tokens
        + [0] * pad
        + pos
        + [0] * pad
        + writes
        + [-1] * pad
        + last
        + [0] * (WIDTH - len(last))
        + lengths
        + [0] * (WIDTH - len(lengths))
        + pages
        + [0] * (WIDTH * COLS - len(pages))
        + spans
        + [0] * (5 * tiles(cap) - len(spans))
    )
    return Layout(keys, len(old), total, cap, values)

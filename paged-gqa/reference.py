"""Fixtures + independent numerical and operational baselines."""

import math

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def metadata(lengths, seed, device="cuda", spare=0):
    """Scramble physical pages. -1 guards unused logical page entries."""
    counts = [(x + 15) // 16 for x in lengths]
    pool = sum(counts) + spare
    ids = torch.randperm(pool, generator=torch.Generator().manual_seed(seed))
    table = torch.full((len(lengths), max(counts)), -1, dtype=torch.int32)
    start = 0
    for b, num in enumerate(counts):
        table[b, :num] = ids[start : start + num]
        start += num
    return table.to(device), torch.tensor(lengths, device=device, dtype=torch.int32), pool


def sample(lengths, seed=211, *, poison=False, device="cuda"):
    table, lens, npages = metadata(lengths, seed, device, spare=3)
    rng = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device=device, dtype=torch.float16)

    q = rand(len(lengths), 12, 128)
    k, v = rand(2, npages, 16, 2, 128).unbind()
    if poison:
        validity = torch.zeros((npages, 16), dtype=torch.bool, device=device)
        for i, n in enumerate(lengths):
            t = torch.arange(n, device=device)
            validity[table[i, t // 16].long(), t % 16] = True
        k[~validity] = float("nan")
        v[~validity] = float("nan")
    return q, k, v, table, lens


def fp32_oracle(q, k, v, table, lens):
    """Exact logical order, one sequence at a time, no page padding in softmax."""
    out = []
    for i, n in enumerate(lens.tolist()):
        ids = table[i, : (n + 15) // 16].long()
        keys, values = [x.index_select(0, ids).flatten(0, 1)[:n].float() for x in (k, v)]
        queries = q[i].float().view(2, 6, 128)
        scores = torch.einsum("hgd,thd->hgt", queries, keys) / math.sqrt(128)
        out.append(torch.einsum("hgt,thd->hgd", scores.softmax(-1), values))
    return torch.stack(out).reshape_as(q)


class SDPA:
    """One-token SDPA. The dense index vector and visibility mask are preplanned."""

    def __init__(self, table, lens):
        self.b = lens.numel()
        self.width = int(lens.max())
        pos = torch.arange(self.width, device=lens.device)
        live = pos[None, :] < lens[:, None]
        # Match original service's row-local safe slot for masked positions.
        raw = table[:, pos // 16] * 16 + pos % 16
        self.indices = torch.where(live, raw, table[:, :1] * 16).flatten().long()
        self.mask = None if bool(live.all()) else live[:, None, None, :]
        self.page_ids = torch.where(table >= 0, table, table[:, :1]).flatten().long()

    def gather(self, k, v):
        def dense(x):
            t = x.view(-1, 2, 128).index_select(0, self.indices)
            return t.view(self.b, self.width, 2, 128).transpose(1, 2)

        return dense(k), dense(v)

    def resident(self, q, keys, values):
        return sdpa(
            q.unsqueeze(2), keys, values, attn_mask=self.mask, enable_gqa=True, is_causal=False
        ).squeeze(2)

    def native(self, q, k, v):
        return self.resident(q, *self.gather(k, v))

    def expanded(self, q, k, v):
        keys, values = self.gather(k, v)
        return sdpa(
            q.unsqueeze(2),
            keys.repeat_interleave(6, dim=1),
            values.repeat_interleave(6, dim=1),
            attn_mask=self.mask,
            is_causal=False,
        ).squeeze(2)

    def folded(self, q, keys, values):
        # Each of the six Q heads sees precisely the same causal history at decode.
        # Fold them into SDPA's query axis. No repeats and no GQA flag required.
        out = sdpa(
            q.view(self.b, 2, 6, 128), keys, values, attn_mask=self.mask, is_causal=False
        )
        return out.reshape_as(q)

    def paged_folded(self, q, k, v):
        # Gather a whole physical page at a time rather than individual rows.
        def gather_pages(x):
            block = x.index_select(0, self.page_ids)
            return block.view(self.b, -1, 2, 128)[:, : self.width].transpose(1, 2)

        return self.folded(q, gather_pages(k), gather_pages(v))


def assert_valid(got, expected):
    torch.testing.assert_close(got.float(), expected, atol=0.003, rtol=0.003)
    return (got.float() - expected).abs().max().item()

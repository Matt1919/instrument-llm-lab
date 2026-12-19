"""FP16 paged single-token attention. Geometry: 12 Q heads, 2 KV heads, d=128.

Q and K already contain positional encoding. The last key is visible.
The scheduler owns page allocation and writes. DecodePlan owns its metadata
and optional reduction scratch; use a separate plan for each concurrent stream.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["width"])
def _attend(
    Q,
    K,
    V,
    Table,
    Length,
    Out,
    Partial,
    LogMass,
    width,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each program owns six query heads sharing one KV head, for one range of keys.
    row = tl.program_id(0)
    part = tl.program_id(1)
    b, kv = row // 2, row % 2
    n = tl.load(Length + b)
    tiles = tl.cdiv(tl.cdiv(n, TILE), SPLITS)
    start = part * tiles * TILE
    if start >= n:
        return
    stop = tl.minimum(n, start + tiles * TILE)

    # Pad the query tile to 16 for tensor-core dot products, not the KV cache.
    h = tl.arange(0, 16)
    d = tl.arange(0, 128)
    heads = row * 6 + h
    q = tl.load(Q + heads[:, None] * 128 + d[None, :], h[:, None] < 6, 0.0)
    top = tl.full([16], -float("inf"), tl.float32)
    mass = tl.full([16], 0.0, tl.float32)
    acc = tl.full([16, 128], 0.0, tl.float32)

    for i in range(start, stop, TILE):
        pos = i + tl.arange(0, TILE)
        live = pos < stop
        page = tl.load(Table + b * width + pos // 16, live, 0)
        offset = ((page * 16 + pos % 16) * 2 + kv) * 128
        ptr = offset[:, None] + d[None, :]
        k = tl.load(K + ptr, live[:, None], 0.0)
        v = tl.load(V + ptr, live[:, None], 0.0)
        scores = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 11.313708498984761)
        scores = tl.where(live[None, :], scores, -float("inf"))

        # Online softmax in base 2. Rescale both older accumulators to the new max.
        new_top = tl.maximum(top, tl.max(scores, axis=1))
        rescale = tl.exp2(top - new_top)
        p = tl.exp2(scores - new_top[:, None])
        mass = mass * rescale + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.float16), v, acc * rescale[:, None])
        top = new_top

    y = acc / mass[:, None]
    if SPLITS == 1:
        tl.store(Out + heads[:, None] * 128 + d[None, :], y, h[:, None] < 6)
    else:
        slots = heads * SPLITS + part
        tl.store(Partial + slots[:, None] * 128 + d[None, :], y, h[:, None] < 6)
        tl.store(LogMass + slots, top + tl.log2(mass), h < 6)


@triton.jit
def _reduce(Length, Partial, LogMass, Out, SPLITS: tl.constexpr, TILE: tl.constexpr):
    head = tl.program_id(0)
    n = tl.load(Length + head // 12)
    tiles = tl.cdiv(tl.cdiv(n, TILE), SPLITS)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, 128)
    slots = head * SPLITS + s
    # Empty partitions never write. Their previous scratch contents must not leak.
    live = s * tiles * TILE < n
    logz = tl.load(LogMass + slots, live, -float("inf"))
    weight = tl.exp2(logz - tl.max(logz, axis=0))
    y = tl.load(Partial + slots[:, None] * 128 + d[None, :], live[:, None], 0.0)
    merged = tl.sum(weight[:, None] * y, axis=0) / tl.sum(weight, axis=0)
    tl.store(Out + head * 128 + d, merged)


def default_splits(longest, tile):
    """Frozen after calibration: aim for two tiles/split, limited to 32 slots."""
    blocks = triton.cdiv(longest, tile)
    target = max(8, triton.next_power_of_2(triton.cdiv(blocks, 2)))
    return min(32, triton.next_power_of_2(blocks), target)


class DecodePlan:
    """Validate once per step; reuse across all layers with identical page maps.

    Table [B,W] contains physical page numbers. Unused columns may contain -1.
    Lengths [B] are positive counts, including the newest token. Immutable after
    planning. Rebuild for a new decoding step. No host synchronization in run().
    """

    def __init__(self, table, lengths, num_pages, *, splits=None, tile=32):
        if (
            not table.is_cuda
            or lengths.device != table.device
            or table.dtype != torch.int32
            or lengths.dtype != torch.int32
        ):
            raise ValueError("table and lengths must be int32 on one CUDA device")
        if table.ndim != 2 or lengths.shape != (table.shape[0],) or not table.numel():
            raise ValueError("expected nonempty table [B,W] and lengths [B]")
        if not 0 < num_pages < 2**19 or table.numel() >= 2**27 or table.size(0) > 65535:
            raise ValueError("outside supported int32 indexing range")
        if tile not in (32, 64, 128):
            raise ValueError("tile must be 32, 64 or 128")
        self.device = table.device
        self.batch, self.width = table.shape
        self.num_pages = num_pages
        self.table = table.contiguous().clone()
        self.lengths = lengths.contiguous().clone()
        # Synchronization is deliberate here. Metadata is not checked on each layer.
        host_table, host_n = self.table.cpu(), self.lengths.cpu()
        for pages, n in zip(host_table, host_n.tolist()):
            if not 1 <= n <= self.width * 16:
                raise ValueError("length outside page table")
            active = pages[: (n + 15) // 16]
            if active.min().item() < 0 or active.max().item() >= num_pages:
                raise ValueError("invalid physical page")
        self.tile = tile
        if splits is None:
            splits = default_splits(host_n.max().item(), tile)
        if type(splits) is not int or splits not in (1, 2, 4, 8, 16, 32, 64):
            raise ValueError("splits must be a power of two up to 64")
        self.splits = splits
        scratch = (self.batch * 12, splits) if splits > 1 else (0, 0)
        self.partial = torch.empty((*scratch, 128), device=self.device, dtype=torch.float32)
        self.log_mass = torch.empty(scratch, device=self.device, dtype=torch.float32)

    def run(self, q, k, v):
        """Return [B,12,128]. K and V are each [physical_pages,16,2,128]."""
        if (
            q.shape != (self.batch, 12, 128)
            or k.shape != (self.num_pages, 16, 2, 128)
            or v.shape != k.shape
        ):
            raise ValueError("expected q[B,12,128], k and v[pages,16,2,128]")
        if not all(
            x.device == self.device
            and x.dtype == torch.float16
            and x.is_contiguous()
            and not x.requires_grad
            for x in (q, k, v)
        ):
            raise ValueError("expected contiguous FP16 inference tensors on plan device")
        out = torch.empty_like(q)
        with torch.cuda.device(self.device):
            _attend[(self.batch * 2, self.splits)](
                q,
                k,
                v,
                self.table,
                self.lengths,
                out,
                self.partial,
                self.log_mass,
                self.width,
                self.splits,
                self.tile,
                num_warps=4,
            )
            if self.splits > 1:
                _reduce[(self.batch * 12,)](
                    self.lengths,
                    self.partial,
                    self.log_mass,
                    out,
                    self.splits,
                    self.tile,
                    num_warps=4,
                )
        return out

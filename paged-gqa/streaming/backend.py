"""Decode-only Qwen2 backend. Pool storage is shared by prefill and every decode step."""

from dataclasses import dataclass

import torch
from paged_gqa import DecodePlan, default_splits
from torch.nn.functional import scaled_dot_product_attention
from transformers.modeling_utils import AttentionInterface

from online.engine import ChunkPool, Scheduler

METHODS = (
    "original",
    "folded",
    "single",
    "split",
    "graph-folded",
    "graph-single",
    "graph-split",
)
PAGE = 16
CAPACITIES = (256, 512, 1024, 1792, 2048)
ALIAS = "ilab_page_decode_v1"


def attend(
    module, query, key, value, attention_mask, *, decode_state, sliding_window=None, **kwargs
):
    """update() has already stored this layer's new K and V, including the current position."""
    if query.size(2) != 1 or sliding_window is not None or attention_mask is not None:
        raise ValueError("expected one full-history decode position")
    q = query.squeeze(2).contiguous()
    if decode_state.plan is None:
        out = decode_state.fold(q, key, value)
    else:
        out = decode_state.plan.run(q, key, value)
    return out.unsqueeze(1), None


AttentionInterface.register(ALIAS, attend)


@dataclass
class HostBatch:
    tokens: list
    positions: list
    blocks: list
    writes: list
    capacity: int


def snapshot(batch, table, context):
    """The allocator owns the only writable page mappings. Check before appending."""
    if not batch or any(len(x) != 1 or k not in table.length for k, x in batch.items()):
        raise ValueError("only active sequences can be decoded")
    pos = [table.length[k] for k in batch]
    if min(pos) < 1 or max(pos) >= context:
        raise ValueError("decode exceeds context")
    n = max(pos) + 1
    cap = next(b for b in CAPACITIES if b >= n)
    writes = [table.append(k, 1)[0] for k in batch]
    return HostBatch(
        [x[0] for x in batch.values()], pos, [table.blocks[k] for k in batch], writes, cap
    )


class DecodeState:
    """One stable set of addresses per bucket, used by one worker stream.

    During replay only values change. CPU metadata is validated before upload.
    The cache slots remain owned by the scheduler until release.
    """

    def __init__(self, storage, batch, cap, method):
        self.batch, self.cap, self.method = batch, cap, method
        self.device = storage.device
        self.width = cap // PAGE
        self.pages = storage.size(2) // PAGE
        self.graph = None
        self.views = [
            tuple(t.view(self.pages, PAGE, 2, 128) for t in pair.unbind())
            for pair in storage.unbind()
        ]
        self.flat = torch.zeros(batch * (4 + self.width), device=self.device, dtype=torch.int32)
        tokens, pos, lens, writes, ids = self.flat.split([batch] * 4 + [batch * self.width])
        self.tokens = tokens.view(batch, 1)
        self.pos = pos.view(batch, 1)
        self.lens = lens.fill_(1)
        self.writes = writes
        self.ids = ids.view(batch, self.width)
        self.plan = None
        if method != "folded":
            single = method == "single"
            self.plan = DecodePlan(
                self.ids,
                self.lens,
                self.pages,
                splits=1 if single else default_splits(cap, 32),
                tile=64 if single else 32,
            )
            # Replace the validated initial zero map with equivalent fixed views.
            # All subsequent maps enter through bind(). Graphs point to these addresses.
            self.plan.table = self.ids
            self.plan.lengths = self.lens
        self.columns = torch.arange(cap, device=self.device, dtype=torch.int32)

    def bind(self, state):
        b = self.batch
        if (len(state.positions), len(state.tokens), len(state.blocks), len(state.writes)) != (
            b,
        ) * 4 or self.cap != state.capacity:
            raise ValueError("bucket mismatch")
        values = [
            *state.tokens,
            *state.positions,
            *(p + 1 for p in state.positions),
            *state.writes,
        ]
        for pos, blocks, w in zip(state.positions, state.blocks, state.writes, strict=True):
            if (
                not 0 <= pos < self.cap
                or len(blocks) != pos // PAGE + 1
                or min(blocks) < 0
                or max(blocks) >= self.pages
                or w != blocks[-1] * PAGE + pos % PAGE
            ):
                raise ValueError("invalid page assignment")
            values.extend(blocks)
            values.extend([blocks[0]] * (self.width - len(blocks)))
        if len(set(state.writes)) != b:
            raise ValueError("duplicate write")
        self.flat.copy_(
            torch.tensor(values, dtype=torch.int32, device="cpu"), non_blocking=True
        )

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kwargs):
        k, v = self.views[layer_idx]
        for dst, src in ((k, key_states), (v, value_states)):
            dst.view(-1, 2, 128).index_copy_(0, self.write_index, src.squeeze(2))
        return k, v

    def fold(self, q, k, v):
        def gather(t):
            return (
                t.index_select(0, self.read_index)
                .view(self.batch, self.cap, 2, 128)
                .transpose(1, 2)
            )

        return scaled_dot_product_attention(
            q.view(self.batch, 2, 6, 128),
            gather(k),
            gather(v),
            attn_mask=self.mask,
            is_causal=False,
        ).reshape_as(q)

    def forward(self, model):
        self.write_index = self.writes.long()
        if self.plan is None:
            self.read_index = self.ids.flatten().long()
            self.mask = (self.columns[None, :] < self.lens[:, None])[:, None, None, :]
        cfg = model.config
        original = cfg._attn_implementation
        try:
            cfg._attn_implementation = ALIAS
            return model(
                input_ids=self.tokens,
                position_ids=self.pos,
                attention_mask={"full_attention": None},
                past_key_values=self,
                decode_state=self,
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            cfg._attn_implementation = original

    def capture(self, model):
        """Prewarm on a side stream. A dummy row owns exactly one slot until warmup ends."""
        self.bind(
            HostBatch(
                [0] * self.batch,
                [0] * self.batch,
                [[i] for i in range(self.batch)],
                [i * PAGE for i in range(self.batch)],
                self.cap,
            )
        )
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(3):
                self.forward(model)
        side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = self.forward(model)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    def call(self, model, state):
        self.bind(state)
        if self.graph is None:
            return self.forward(model)
        self.graph.replay()
        return self.output


class LivePool(ChunkPool):
    def prepare_chunk(self, batch):
        seen = [key in self.table.length for key in batch]
        if not any(seen):
            return super().prepare_chunk(batch)
        return {"decode": snapshot(batch, self.table, self.context)}


class Router:
    """Single owner of the model. Never change implementations from concurrent workers."""

    def __init__(self, model, pool, method):
        self.model, self.pool = model, pool
        self.backend = method.removeprefix("graph-")
        self.captured = method.startswith("graph-")
        self.states = {}
        self.calls = 0
        self.replays = 0

    def prepare(self, batch, cap):
        if self.pool.table.blocks:
            raise RuntimeError("warm up only on an idle engine")
        if cap not in CAPACITIES or not 1 <= batch <= self.pool.width:
            raise ValueError("invalid warmup bucket")
        if (batch, cap) not in self.states:
            state = DecodeState(self.pool.storage, batch, cap, self.backend)
            if self.captured:
                state.capture(self.model)
            self.states[batch, cap] = state

    def __call__(self, decode=None, **kwargs):
        if decode is None:
            return self.model(**kwargs)
        key = (len(decode.tokens), decode.capacity)
        if key not in self.states:
            # Cold or rare shapes must never overwrite live KV during capture.
            self.states[key] = DecodeState(self.pool.storage, *key, self.backend)
        state = self.states[key]
        self.calls += 1
        self.replays += int(state.graph is not None)
        return state.call(self.model, decode)


def build(model, method):
    """One four-slot worker. Whole-prompt prefill stays identical in all variants."""
    cfg = model.config
    if method not in METHODS:
        raise ValueError(method)
    if (
        (
            cfg.model_type,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.hidden_size,
            cfg.vocab_size,
        )
        != ("qwen2", 28, 12, 2, 1536, 151936)
        or model.training
        or model.dtype != torch.float16
        or model.device.type != "cuda"
        or any(t != "full_attention" for t in cfg.layer_types)
    ):
        raise ValueError("expected the pinned FP16 Qwen2.5-1.5B model on CUDA")
    engine = Scheduler(model, "whole")
    if method != "original":
        engine.pool = LivePool(model, 4, 2048, PAGE)
        engine.pool.reset()
        engine.model = Router(model, engine.pool, method)
    # Make all padding finite for the folded SDPA control.
    engine.pool.storage.zero_()
    return engine

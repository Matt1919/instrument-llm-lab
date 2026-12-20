"""One serving thread owns the page table, model and scratch pool."""

from threading import Lock

import torch
from transformers.modeling_utils import AttentionInterface
from mixed.engine import Inputs, Worker as Mixed
from mixed.layout import WIDTH, COLS, PAGE, tiles
from serving.pages import PageTable
from streaming.workload import warm
from .layout import CAPS, BUDGET, select, pack
from .attention import attend

ALIAS = "ilab_chunked_v1"


def attention(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    chunk_state,
    sliding_window=None,
    **kwargs,
):
    if attention_mask is not None or sliding_window is not None or query.size(0) != 1:
        raise ValueError("unexpected packed input")
    q = query[0].transpose(0, 1).contiguous()
    return attend(
        q, key, value, *chunk_state.cache[module.layer_idx], chunk_state
    ).unsqueeze(0), None


AttentionInterface.register(ALIAS, attention)


class Slice(Inputs):
    def __init__(self, storage, cap):
        sizes = (cap, cap, cap, WIDTH, WIDTH, WIDTH * COLS, 5 * tiles(cap))
        self.flat = torch.empty(sum(sizes), device=storage.device, dtype=torch.int32)
        ids, pos, self.slots, self.last, self.lengths, self.pages, spans = (
            self.flat.split(sizes)
        )
        self.ids, self.pos, self.tiles = ids[None, :], pos[None, :], spans.view(-1, 5)
        self.cap = cap
        self.cache = [pair.unbind() for pair in storage.unbind()]
        self.graph = None
        # No live result or input aliases scratch from another bucket.
        self.output = torch.empty(WIDTH, device=storage.device, dtype=torch.long)

    def forward(self, model):
        cfg = model.config
        before = cfg._attn_implementation
        try:
            cfg._attn_implementation = ALIAS
            hidden = model(
                input_ids=self.ids,
                position_ids=self.pos,
                attention_mask={"full_attention": None},
                past_key_values=self,
                chunk_state=self,
                use_cache=True,
                logits_to_keep=self.last.long(),
            )
            return hidden.logits[0].argmax(-1)
        finally:
            cfg._attn_implementation = before

    def capture(self, model, side, pool):
        self.bind(
            pack(PageTable(512, PAGE), {}, {"warm": [1] * self.cap}, cap=self.cap)
        )
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.forward(model)
        side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side, pool=pool):
            self.output.copy_(self.forward(model))
        self.graph.replay()
        torch.cuda.synchronize()


class Worker(Mixed):
    def __init__(self, model, *, shared=True, budget=BUDGET):
        super().__init__(model)
        self.shared = shared
        self.budget = budget
        self.lock = Lock()

    @torch.inference_mode()
    def prepare(self, first):
        with self.lock:
            if self.active or self.pool.table.blocks or self.buckets:
                raise RuntimeError("capture requires a new idle worker")
            warm(self.base, "graph-split", first)
            side = torch.cuda.Stream()
            scratch = torch.cuda.graph_pool_handle() if self.shared else None
            for cap in reversed(CAPS):
                state = Slice(self.pool.storage, cap)
                state.capture(self.model.model, side, scratch)
                self.buckets[cap] = state
            pools = {b.graph.pool() for b in self.buckets.values()}
            if len(pools) != (1 if self.shared else len(CAPS)):
                raise RuntimeError("unexpected allocator pool count")

    @torch.inference_mode()
    def step(self):
        with self.lock:
            self.advance()

    def advance(self):
        pending = {k: j.ids for k, j in self.active.items() if not j.tokens}
        if not pending:
            self.stats["decode"] += 1
            return self.base.step()
        old = {k: j.tokens[-1] for k, j in self.active.items() if j.tokens}
        table = self.pool.table
        pieces = select(table, pending, len(old), self.budget)
        resumed = sum(k in table.length for k in pieces)
        batch = pack(table, old, pieces)
        # Synchronous CPU consumption finishes the replay before the next call.
        values = self.buckets[batch.cap].predict(self.model.model, batch).tolist()
        self.stats.update(
            prompt=1,
            real=batch.real,
            padding=batch.cap - batch.real,
            resumed=resumed,
            decode_rows=len(old),
        )
        self.base.last_prefill = True
        for key, token in zip(batch.keys, values):
            job = self.active[key]
            if key in pieces and table.length[key] < len(job.ids):
                self.stats["partial"] += 1
                continue
            job.tokens.append(token)
            done = len(job.tokens) == job.limit or token in self.base.stops
            if done:
                self.release(key)
            job.emit(token, done)

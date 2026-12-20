"""Single-owner mixed scheduler. Decode-only iterations keep the original split-KV graphs."""

from collections import Counter

import torch
from transformers.modeling_utils import AttentionInterface

from serving.pages import PageTable
from streaming.backend import build
from streaming.workload import warm

from .attention import attend, write
from .layout import CAPS, COLS, PAGE, WIDTH, pack, tiles

ALIAS = "ilab_mixed_v1"


def forward_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    mixed_state,
    sliding_window=None,
    **kwargs,
):
    if attention_mask is not None or sliding_window is not None or query.size(0) != 1:
        raise ValueError("unexpected packed input")
    q = query[0].transpose(0, 1).contiguous()
    keys, values = mixed_state.cache[module.layer_idx]
    result = attend(q, key, value, keys, values, mixed_state)
    return result.unsqueeze(0), None


AttentionInterface.register(ALIAS, forward_attention)


class Inputs:
    """Addresses are stable. All sequence-dependent values are supplied by bind()."""

    def __init__(self, storage, cap):
        sizes = (cap, cap, cap, WIDTH, WIDTH, WIDTH * COLS, 3 * tiles(cap))
        self.flat = torch.empty(sum(sizes), device=storage.device, dtype=torch.int32)
        ids, pos, self.slots, self.last, self.lengths, self.pages, segments = (
            self.flat.split(sizes)
        )
        self.ids = ids[None, :]
        self.pos = pos[None, :]
        self.tiles = segments.view(-1, 3)
        self.cap = cap
        self.cache = [pair.unbind() for pair in storage.unbind()]
        self.graph = None

    def bind(self, batch):
        if batch.cap != self.cap or len(batch.values) != self.flat.numel():
            raise ValueError("wrong input bucket")
        self.flat.copy_(
            torch.tensor(batch.values, dtype=torch.int32, device="cpu"),
            non_blocking=True,
        )

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kwargs):
        k = key_states[0].transpose(0, 1).contiguous()
        v = value_states[0].transpose(0, 1).contiguous()
        write(k, v, self.slots, *self.cache[layer_idx])
        return k, v

    def forward(self, model):
        cfg = model.config
        original = cfg._attn_implementation
        try:
            cfg._attn_implementation = ALIAS
            hidden = model(
                input_ids=self.ids,
                position_ids=self.pos,
                attention_mask={"full_attention": None},
                past_key_values=self,
                mixed_state=self,
                use_cache=True,
                logits_to_keep=self.last.long(),
            )
            return hidden.logits[0].argmax(-1)
        finally:
            cfg._attn_implementation = original

    def capture(self, model, side):
        dummy = pack(PageTable(512, PAGE), {}, {"warm": [1] * self.cap}, cap=self.cap)
        self.bind(dummy)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.forward(model)
        side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = self.forward(model)
        self.graph.replay()
        torch.cuda.synchronize()

    def predict(self, model, batch):
        self.bind(batch)
        if self.graph is None:
            return self.forward(model)
        self.graph.replay()
        return self.output


class Worker:
    def __init__(self, model, mix=True, graphs=True):
        self.base = build(model, "graph-split")
        self.model, self.pool = self.base.model, self.base.pool
        self.active = self.base.active
        self.free, self.add, self.release = (
            self.base.free,
            self.base.add,
            self.base.release,
        )
        self.mix, self.graphs = mix, graphs
        self.buckets = {}
        self.stats = Counter()

    @torch.inference_mode()
    def prepare(self, first, caps=CAPS):
        if self.active or self.pool.table.blocks:
            raise RuntimeError("capture requires an idle cache")
        warm(self.base, "graph-split", first)
        if self.graphs:
            side = torch.cuda.Stream()
            for cap in caps:
                if cap not in CAPS:
                    raise ValueError("unexpected graph capacity")
                if cap not in self.buckets:
                    state = Inputs(self.pool.storage, cap)
                    state.capture(self.model.model, side)
                    self.buckets[cap] = state

    @torch.inference_mode()
    def step(self):
        new = {k: j.ids for k, j in self.active.items() if not j.tokens}
        old = {k: j.tokens[-1] for k, j in self.active.items() if j.tokens}
        if not new or (old and not self.mix and self.base.last_prefill):
            self.stats["decode"] += 1
            return self.base.step()
        if not self.mix:
            old = {}
        batch = pack(self.pool.table, old, new)
        state = self.buckets.get(batch.cap) if self.graphs else None
        if state is None:
            # Do not capture unknown shapes on live addresses.
            state = Inputs(self.pool.storage, batch.cap)
        result = state.predict(self.model.model, batch).tolist()
        self.stats["prompt"] += 1
        self.stats["mixed"] += int(bool(old))
        self.stats["replay"] += int(state.graph is not None)
        self.stats["real"] += batch.real
        self.stats["padding"] += batch.cap - batch.real
        self.base.last_prefill = True
        for k, token in zip(batch.keys, result[: len(batch.keys)], strict=True):
            job = self.active[k]
            job.tokens.append(token)
            done = len(job.tokens) == job.limit or token in self.base.stops
            if done:
                self.release(k)
            job.emit(token, done)

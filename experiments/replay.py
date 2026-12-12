"""Batch-one Qwen2 decoding. Static addresses for decode, original prefill, no concurrency."""
from types import SimpleNamespace
from time import perf_counter

import torch
from transformers import DynamicCache


class Cursor:
    def __init__(self):
        self.length = 0

    def crop(self, length):
        if length < 0 or length > self.length:
            raise ValueError((self.length, length))
        self.length = length


class Buffers:
    def __init__(self, model, capacity):
        cfg = model.config
        assert not any(t != "full_attention" for t in cfg.layer_types)
        shape = (1, cfg.num_key_value_heads, capacity, cfg.hidden_size // cfg.num_attention_heads)
        self.bank = [tuple(torch.zeros(shape,device=model.device,dtype=model.dtype) for _ in range(2))
                     for _ in range(cfg.num_hidden_layers)]

    def prime(self, cache, n):
        for i, pair in enumerate(self.bank):
            for dst, src in zip(pair, cache[i], strict=True):
                dst[:, :, :n].copy_(src)

    def update(self, key, value, layer_idx, cache_kwargs):
        keys, values = self.bank[layer_idx]
        index = cache_kwargs["cache_position"]
        keys.index_copy_(2, index, key)
        values.index_copy_(2, index, value)
        return keys, values


class Step:
    def __init__(self, model, bank, n, capacity, draft):
        self.model = model
        self.bank = bank
        self.draft = draft
        self.ids = torch.zeros(1,n,dtype=torch.long,device=model.device)
        self.base = torch.zeros((),dtype=torch.long,device=model.device)
        self.offsets = torch.arange(n,device=model.device)
        self.slots = torch.arange(capacity,device=model.device)
        self.graph = torch.cuda.CUDAGraph()
        for _ in range(3):
            self.forward()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.output = self.forward()

    def forward(self):
        positions = self.base + self.offsets
        # A shorter prompt or a rejected token may leave old entries beyond the cursor.
        mask = (self.slots[None,:] <= positions[:,None])[None,None,:,:]
        return self.model(self.ids, position_ids=positions[None,:], cache_position=positions,
                          past_key_values=self.bank, attention_mask={"full_attention":mask},
                          use_cache=True, logits_to_keep=1 if self.draft else 0).logits

    def run(self, ids, start, replay):
        self.ids.copy_(ids)
        self.base.fill_(start)
        if not replay:
            return self.forward()
        self.graph.replay()
        return self.output


class GraphModel:
    @torch.inference_mode()
    def __init__(self, model, draft, capacity=512):
        self.model = model
        self.draft = draft
        self.capacity = capacity
        self.replay = True
        self.calls = 0
        self.replays = 0
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        t0 = perf_counter()
        self.bank = Buffers(model, capacity)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.steps = {n:Step(model, self.bank, n, capacity, draft) for n in (1,2)}
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.setup_s = perf_counter() - t0
        self.extra_mib = (torch.cuda.memory_allocated()-before)/2**20

    def __call__(self, ids, past_key_values, logits_to_keep=0):
        cursor = past_key_values
        start = cursor.length
        n = ids.shape[1]
        if start+n > self.capacity or ids.shape[0]!=1:
            raise ValueError("Graph supports batch=1, at most 512 cached positions")
        if start == 0:
            cache = DynamicCache()
            out = self.model(ids, past_key_values=cache, logits_to_keep=logits_to_keep)
            self.bank.prime(cache,n)
            logits = out.logits
        else:
            self.calls += 1
            self.replays += int(self.replay)
            logits = self.steps[n].run(ids, start, self.replay)
            if logits_to_keep:
                logits = logits[:, -logits_to_keep:]
        cursor.length += n
        return SimpleNamespace(logits=logits)

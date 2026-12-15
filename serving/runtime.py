"""Single-device, greedy Qwen2 burst executor. All requests arrive at t=0."""
from collections import deque
from dataclasses import dataclass
from time import perf_counter_ns

import torch

from .pages import PageTable


@dataclass(frozen=True)
class Request:
    key: str
    ids: tuple
    limit: int


class Pool:
    """Persistent pages with dense gather for the pinned SDPA implementation."""
    def __init__(self, model, width, context, page):
        cfg = model.config
        if width < 1 or context < 1 or page < 1 or context % page:
            raise ValueError("Use whole pages per context")
        self.device = model.device
        self.width, self.context, self.page = width, context, page
        self.storage = torch.empty(
            cfg.num_hidden_layers, 2, width * context, cfg.num_key_value_heads,
            cfg.hidden_size // cfg.num_attention_heads, dtype=model.dtype, device=model.device)

    def reset(self):
        self.table = PageTable(self.width * self.context // self.page, self.page)

    def tensor(self, values):
        return torch.tensor(values, dtype=torch.long, device=self.device)

    def prepare(self, batch, prefill):
        keys = list(batch)
        width = max(map(len, batch.values()))
        positions, writes, valid, tokens = [], [], [], []
        for i, (key, ids) in enumerate(batch.items()):
            start = self.table.length.get(key, 0)
            if prefill != (start == 0) or not ids or (not prefill and len(ids) != 1):
                raise ValueError("Invalid prefill or decode state")
            if start + len(ids) > self.context:
                raise ValueError("Context exhausted")
            pad = width - len(ids)
            tokens.append([0] * pad + list(ids))
            positions.append([0] * pad + list(range(start, start + len(ids))))
            writes.extend(self.table.append(key, len(ids)))
            valid.extend(range(i * width + pad, (i + 1) * width))
        self.write_idx = self.tensor(writes)
        self.select_idx = self.tensor(valid) if len(valid) != len(keys)*width else None
        self.batch_size = len(keys)
        lengths = self.tensor([self.table.length[k] for k in keys])
        if prefill:
            self.read_idx = None
            col = torch.arange(width, device=self.device)
            actual = col[None, :] >= width - lengths[:, None]
            mask = actual[:, None, :] & (col[:, None] >= col[None, :])
        else:
            paths = [self.table.slots(k) for k in keys]
            longest = max(map(len, paths))
            # Pad reads with an owned slot. The attention mask hides every duplicate.
            self.read_idx = self.tensor([i for path in paths for i in
                                         path + [path[0]] * (longest - len(path))])
            mask = (torch.arange(longest, device=self.device)[None, :] < lengths[:, None])[:, None, :]
        return dict(input_ids=self.tensor(tokens), position_ids=self.tensor(positions),
                    cache_position=torch.arange(width, device=self.device),
                    attention_mask={"full_attention": mask[:, None, :, :]},
                    past_key_values=self, use_cache=True, logits_to_keep=1)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        result = []
        for store, src in zip(self.storage[layer_idx].unbind(), (key_states, value_states)):
            b, heads, n, dim = src.shape
            flat = src.transpose(1, 2).reshape(b*n, heads, dim)
            if self.select_idx is not None:
                flat = flat.index_select(0, self.select_idx)
            store.index_copy_(0, self.write_idx, flat)
            if self.read_idx is None:
                result.append(src)
            else:
                dense = store.index_select(0, self.read_idx)
                result.append(dense.view(b, -1, heads, dim).transpose(1, 2))
        return tuple(result)


class Executor:
    def __init__(self, model, width=4, context=512, page=16, continuous=True):
        self.model = model
        if getattr(model.config, "use_sliding_window", False):
            raise ValueError("Only full attention is supported")
        self.pool = Pool(model, width, context, page)
        self.continuous = continuous
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def step(self, batch, prefill):
        inputs = self.pool.prepare(batch, prefill)
        return self.model(**inputs).logits[:, -1].argmax(dim=-1).tolist()

    @torch.inference_mode()
    def run(self, requests):
        jobs = {q.key: q for q in requests}
        if not jobs or len(jobs) != len(requests):
            raise ValueError("Expected nonempty, unique requests")
        if any(not q.ids or q.limit < 1 or len(q.ids)+q.limit-1 > self.pool.context
               for q in requests):
            raise ValueError("Invalid request length")
        self.pool.reset()
        table = self.pool.table
        waiting = deque(jobs)
        active, outputs = {}, {k: [] for k in jobs}
        first, end, steps = {}, {}, []
        if self.pool.device.type == "cuda":
            torch.cuda.synchronize(self.pool.device)
        start = perf_counter_ns()
        while waiting or active:
            admit = waiting and len(active) < self.pool.width and (self.continuous or not active)
            if admit:
                take = min(len(waiting), self.pool.width-len(active))
                incoming = [waiting.popleft() for _ in range(take)]
                batch = {k: jobs[k].ids for k in incoming}
            else:
                batch = {k: (token,) for k, token in active.items()}
            tokens = self.step(batch, bool(admit))
            elapsed = (perf_counter_ns()-start)/1e6
            steps.append([int(bool(admit)), list(batch), elapsed])
            for key, token in zip(batch, tokens, strict=True):
                first.setdefault(key, elapsed)
                outputs[key].append(token)
                if token in self.eos or len(outputs[key]) == jobs[key].limit:
                    end[key] = elapsed
                    active.pop(key, None)
                    table.release(key)
                else:
                    active[key] = token
        total = (perf_counter_ns()-start)/1e6
        table.check()
        assert len(table.free) == table.count and len(end) == len(jobs)
        return dict(ms=total, steps=steps, first=first, end=end, tokens=outputs,
                    peak_slots=table.peak_slots, peak_waste=table.peak_waste,
                    reuses=table.reuses, pool_bytes=self.pool.storage.nbytes)

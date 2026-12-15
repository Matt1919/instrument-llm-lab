"""Paged Qwen2 prefill with per-row continuation positions and causal masks."""
import torch

from serving.runtime import Pool


class ChunkPool(Pool):
    def prepare_chunk(self, batch):
        width = max(map(len, batch.values()))
        positions, writes, valid, tokens, paths = [], [], [], [], []
        for i, (key, ids) in enumerate(batch.items()):
            start = self.table.length.get(key, 0)
            if not ids or start + len(ids) > self.context:
                raise ValueError("Invalid chunk length")
            pad = width - len(ids)
            tokens.append([0]*pad + list(ids))
            positions.append([0]*pad + list(range(start, start + len(ids))))
            writes.extend(self.table.append(key, len(ids)))
            valid.extend(range(i*width+pad, (i+1)*width))
            paths.append(self.table.slots(key))
        self.write_idx = self.tensor(writes)
        self.select_idx = self.tensor(valid) if len(valid) != width*len(batch) else None
        longest = max(map(len, paths))
        self.read_idx = self.tensor([s for p in paths for s in p + [p[0]]*(longest-len(p))])
        pos = self.tensor(positions)
        col = torch.arange(longest, device=self.device)
        # Row-local absolute positions exclude future tokens and padded KV slots.
        mask = col[None, None, :] <= pos[:, :, None]
        return dict(input_ids=self.tensor(tokens), position_ids=pos,
                    cache_position=torch.arange(width, device=self.device),
                    attention_mask={"full_attention": mask[:, None, :, :]},
                    past_key_values=self, use_cache=True, logits_to_keep=1)


class Scheduler:
    def __init__(self, model, policy, width=4, context=2048):
        self.pool = ChunkPool(model, width, context, 16)
        self.pool.reset()
        self.model = model
        self.policy = policy
        self.chunk = {"waves": context, "whole": context, "c64": 64, "c128": 128}[policy]
        self.active = {}
        self.last_prefill = False
        eos = model.generation_config.eos_token_id
        self.stops = set(eos if isinstance(eos, list) else [eos])

    def free(self):
        if self.policy == "waves" and self.active:
            return 0
        return self.pool.width-len(self.active)

    def add(self, job):
        if len(self.active) >= self.pool.width or job.key in self.active:
            raise ValueError("Admission error")
        self.active[job.key] = job

    def release(self, key):
        self.active.pop(key)
        if key in self.pool.table.length:
            self.pool.table.release(key)
        if not self.active:
            self.pool.table.check()
            assert len(self.pool.table.free) == self.pool.table.count
            self.last_prefill = False

    @torch.inference_mode()
    def step(self):
        pre, dec = {}, {}
        for key, job in self.active.items():
            if job.tokens:
                dec[key] = [job.tokens[-1]]
            else:
                start = self.pool.table.length.get(key, 0)
                pre[key] = job.ids[start:start+self.chunk]
        use_pre = bool(pre) and (not dec or not self.last_prefill)
        batch = pre if use_pre else dec
        args = self.pool.prepare_chunk(batch)
        logits = self.model(**args).logits[:, -1]
        tokens = logits.argmax(dim=-1).tolist()
        self.last_prefill = use_pre
        for key, token in zip(batch, tokens, strict=True):
            job = self.active[key]
            if use_pre and self.pool.table.length[key] < len(job.ids):
                continue
            job.tokens.append(token)
            done = len(job.tokens) == job.limit or token in self.stops
            if done:
                self.release(key)
            job.emit(token, done)

"""Prompt packing for the whole-prompt scheduler only. Decode shares the same pool."""

from itertools import accumulate
from types import SimpleNamespace

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from transformers.modeling_utils import AttentionInterface

from .backend import Router, build

ALIAS = "ilab_packed_prompt_v1"


def attend(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    sizes,
    scaling,
    sliding_window=None,
    **kw,
):
    """Each causal attention call sees only one prompt. Projections and MLPs are shared."""
    if sliding_window is not None or attention_mask is not None or query.size(0) != 1:
        raise ValueError("unexpected packed attention layout")
    parts = (x.split(sizes, dim=2) for x in (query, key, value))
    answers = []
    for q, k, v in zip(*parts, strict=True):
        out = sdpa(
            q,
            k.repeat_interleave(6, dim=1),
            v.repeat_interleave(6, dim=1),
            is_causal=True,
            scale=scaling,
        )
        answers.append(out.transpose(1, 2))
    return (answers[0] if len(answers) == 1 else torch.cat(answers, dim=1)), None


AttentionInterface.register(ALIAS, attend)


class Prompt:
    def __init__(self, pool, batch):
        self.sizes = tuple(map(len, batch.values()))
        if not self.sizes or min(self.sizes) < 1 or max(self.sizes) > pool.context:
            raise ValueError("invalid prompt length")
        self.storage = pool.storage
        self.slots = pool.tensor(
            [i for k, x in batch.items() for i in pool.table.append(k, len(x))]
        )
        self.ids = pool.tensor([[i for seq in batch.values() for i in seq]])
        self.positions = pool.tensor([[i for size in self.sizes for i in range(size)]])
        self.last = pool.tensor([end - 1 for end in accumulate(self.sizes)])

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kwargs):
        for dst, src in zip(
            self.storage[layer_idx].unbind(), (key_states, value_states), strict=True
        ):
            dst.index_copy_(0, self.slots, src[0].transpose(0, 1))
        return key_states, value_states

    def forward(self, model):
        cfg = model.config
        original = cfg._attn_implementation
        try:
            cfg._attn_implementation = ALIAS
            out = model(
                input_ids=self.ids,
                position_ids=self.positions,
                attention_mask={"full_attention": None},
                past_key_values=self,
                use_cache=True,
                sizes=self.sizes,
                logits_to_keep=self.last,
            )
            # Restore the scheduler contract [batch, 1, vocab].
            return SimpleNamespace(logits=out.logits.transpose(0, 1))
        finally:
            cfg._attn_implementation = original


class PromptRouter(Router):
    def __call__(self, prompt=None, **kwargs):
        if prompt is not None:
            return prompt.forward(self.model)
        return super().__call__(**kwargs)


class Inputs:
    """Intercept a fresh prompt before padding. Record shapes for both arms of the trial."""

    def __init__(self, pool, packed):
        self.pool, self.packed = pool, packed
        self.width, self.table = pool.width, pool.table
        self.shapes = []

    def prepare_chunk(self, batch):
        if not any(k in self.table.length for k in batch):
            self.shapes.append(list(map(len, batch.values())))
            if self.packed:
                return {"prompt": Prompt(self.pool, batch)}
        return self.pool.prepare_chunk(batch)


def create(model, method):
    base = method.replace("graph-packed-", "graph-")
    engine = build(model, base)
    packed = method != base
    if packed:
        engine.model = PromptRouter(model, engine.pool, base)
    engine.pool = Inputs(engine.pool, packed)
    return engine

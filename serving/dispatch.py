"""Profile four full-prefill paths separately from their timed runs."""
from collections import Counter
from itertools import product
import random
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import DynamicCache, masking_utils
from transformers.integrations import sdpa_attention

from tasks import CASES
from .common import clock, load, main

ARMS = list(product(["implicit", "explicit"], ["native", "expanded"]))


def run(directory):
    model, tok, env = load(directory, 73, ["serving/dispatch.py"])
    rng = random.Random(env["seed"])
    evidence = "\n".join(dict.fromkeys(
        f"{c['doc']} p.{c['page']} {c['evidence']}" for c in CASES))
    inputs = {q["id"]: tok.apply_chat_template([
        {"role": "system", "content": "请只根据以下仪器资料简短回答问题。\n" + evidence},
        {"role": "user", "content": q["doc"] + " " + q["question"]}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
        for q in CASES if q["split"] == "test"}
    keys = list(inputs)[:8]

    def forward(key):
        cache = DynamicCache()
        start = clock()
        out = model(input_ids=inputs[key], past_key_values=cache,
                    use_cache=True, logits_to_keep=1).logits
        token = out[0, -1].argmax().item()
        return dict(ms=(clock()-start)/1e6, token=token)

    def trial(key, arm):
        nonlocal explicit, native
        explicit, native = arm[0] == "explicit", arm[1] == "native"
        return dict(arm="_".join(arm), **forward(key))

    def trace(key, arm):
        seen = Counter()
        original = torch.nn.functional.scaled_dot_product_attention

        def observe(query, k, v, **kwargs):
            signature = (query.shape[1], k.shape[1], kwargs.get("attn_mask") is not None,
                         bool(kwargs.get("is_causal")), bool(kwargs.get("enable_gqa")))
            seen[signature] += 1
            return original(query, k, v, **kwargs)

        activities = [ProfilerActivity.CPU]
        if ProfilerActivity.CUDA in torch.profiler.supported_activities():
            activities.append(ProfilerActivity.CUDA)
        with patch.object(torch.nn.functional, "scaled_dot_product_attention", observe):
            with profile(activities=activities) as session:
                trial(key, arm)
        expected = (12, 2 if native else 12, explicit, not explicit, native)
        if seen != {expected: model.config.num_hidden_layers}:
            raise RuntimeError(f"Unexpected SDPA call {seen}")
        ops = {e.key: e.count for e in session.key_averages()
               if "scaled_dot_product" in e.key or e.key in ("aten::bmm", "aten::_softmax")}
        kernels = {}
        for e in session.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                row = kernels.setdefault(e.name, dict(calls=0, us=0))
                row["calls"] += 1
                row["us"] += e.device_time_total
        return dict(arm="_".join(arm), sdpa_args=list(expected), layers=sum(seen.values()),
                    ops=ops, kernels=kernels)

    rows = []
    explicit = native = False
    with patch.object(masking_utils, "_ignore_causal_mask_sdpa", lambda *a, **k: not explicit), \
            patch.object(sdpa_attention, "use_gqa_in_sdpa", lambda *a: native):
        for key in keys[:2]:
            for arm in ARMS:
                trial(key, arm)
        for rnd in range(3):
            for key in rng.sample(keys, len(keys)):
                rows.append(dict(id=key, length=inputs[key].shape[1], round=rnd,
                                 trials=[trial(key, a) for a in rng.sample(ARMS, 4)]))
            print(f"Timing round {rnd+1} complete", flush=True)
        traces = [trace(keys[0], arm) for arm in ARMS]
    for t in traces:
        print(t["arm"], t["ops"], len(t["kernels"]), flush=True)
    return dict(env=env, rows=rows, traces=traces)


if __name__ == "__main__":
    main(run)

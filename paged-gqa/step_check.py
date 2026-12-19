"""Wall time of 28 attention calls with different K/V per layer, including metadata.

This is an eager attention-only proxy, not an LLM or a tokens/sec benchmark.
"""

import random
import time

import torch
from cases import shapes
from paged_gqa import DecodePlan
from reference import SDPA, sample
from timing import env, medians, worker, write


class FoldPlan(SDPA):
    def __init__(self, table, lens):
        # Precompute only the page ids and mask needed for the folded control.
        self.b = lens.numel()
        self.width = int(lens.max())
        self.page_ids = torch.where(table >= 0, table, table[:, :1]).flatten().long()
        if int(lens.min()) == self.width:
            self.mask = None
        else:
            pos = torch.arange(self.width, device=table.device)
            self.mask = (pos[None, :] < lens[:, None])[:, None, None, :]


def measure_step(tag, lengths, seed, layers=28, rounds=35):
    q, k, v, table, lens = sample(lengths, seed)
    rng = torch.Generator(device="cuda").manual_seed(seed + 1024)

    def many(tensor):
        return torch.randn(
            layers, *tensor.shape, device="cuda", dtype=tensor.dtype, generator=rng
        ).unbind()

    inputs = list(zip(many(q), many(k), many(v)))

    def run(method):
        if method == "folded":
            fn = FoldPlan(table, lens).paged_folded
        else:
            arg = {} if method == "paged" else dict(splits=1, tile=64)
            fn = DecodePlan(table, lens, len(k), **arg).run
        for layer in inputs:
            out = fn(*layer)
        return out

    methods = ["folded", "paged", "unsplit64"]
    ref = run("folded")
    errors = {}
    for name in methods:
        out = run(name)
        torch.testing.assert_close(out, ref, rtol=0.003, atol=0.003)
        errors[name] = (out.float() - ref.float()).abs().max().item()
    for _ in range(5):
        for name in methods:
            run(name)
    torch.cuda.synchronize()
    order = random.Random(seed)
    samples = []
    for _ in range(rounds):
        row = {}
        for name in order.sample(methods, len(methods)):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            run(name)
            torch.cuda.synchronize()
            row[name] = (time.perf_counter_ns() - start) / 1000
        samples.append(row)
    print(tag, medians(samples))
    return dict(
        case=tag,
        lengths=lengths,
        seed=seed,
        layers=layers,
        rounds=rounds,
        kv_bytes=layers * k.numel() * k.element_size() * 2,
        final_max_abs=errors,
        us=medians(samples),
        samples=samples,
    )


if __name__ == "__main__":
    with worker():
        payload = dict(environment=env(), cases=[])
        configs = dict(shapes())
        for i, tag in enumerate(("B1-T256", "B4-T1024", "lab-mix", "B8-T2048")):
            payload["cases"].append(measure_step(tag, configs[tag], 1743 + i))
            write("step.json", payload)

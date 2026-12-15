"""Size an offline KV pool from request bounds. No assumptions about early EOS."""
from math import ceil
import random

import torch

from .benchmark import reference
from .common import ROOT, load, main, read
from .pages import PageTable
from .runtime import Executor, Pool, Request


def budget(requests, policy, width=4, context=512):
    bounds = sorted((len(q.ids)+q.limit-1 for q in requests), reverse=True)
    if not bounds or width < 1 or not 0 < bounds[0] <= context:
        raise ValueError("Request exceeds context")
    if policy == "full":
        return width*context, context
    if policy == "tight":
        return width*bounds[0], bounds[0]
    if policy != "pages":
        raise ValueError(policy)
    return sum(ceil(n/16)*16 for n in bounds[:width]), 16


class BoundedPool(Pool):
    def __init__(self, model, slots, page, width=4, context=512):
        # Physical size and logical per-request context are independent.
        super().__init__(model, 1, slots, page)
        self.width, self.context = width, context

    def reset(self):
        self.table = PageTable(self.storage.shape[2] // self.page, self.page)


class Offline(Executor):
    def __init__(self, model, requests, policy):
        self.model, self.continuous = model, True
        self.requests = tuple(requests)
        self.pool = BoundedPool(model, *budget(self.requests, policy))
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def run(self, requests):
        if tuple(requests) != self.requests:
            raise ValueError("Recompute capacity for a different burst")
        return super().run(self.requests)


def run(directory):
    model, tok, env = load(directory, 103, ["serving/pages.py", "serving/runtime.py",
                                           "serving/benchmark.py", "serving/capacity.py",
                                           "serving/burst.json"])
    rng = random.Random(env["seed"])
    data = read(ROOT/"serving/burst.json")
    result = dict(env=env, workloads={})
    for name in ("mixed", "uniform", "skew"):
        workload = data["workloads"]["uniform" if name == "skew" else name]
        jobs = [Request(q["key"], tuple(q["ids"]), q["limit"]) for q in workload["requests"]]
        oracle = workload["oracle"]
        if name == "skew":
            lengths = [480, 64, 80, 96, 112, 128, 144, 160]
            jobs = [Request("S"+str(i), (jobs[i].ids*3)[:n], 8) for i, n in enumerate(lengths)]
            oracle = {q.key: reference(model, q, set(data["eos"])) for q in jobs}
        runs = []
        for mode in rng.sample(["full", "tight", "pages"], 3):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            engine = Offline(model, jobs, mode)
            torch.cuda.synchronize()
            delta = torch.cuda.memory_allocated()-before
            out = engine.run(jobs)
            runs.append(dict(mode=mode, delta=delta, pool_bytes=out["pool_bytes"],
                             peak_slots=out["peak_slots"], tokens=out["tokens"]))
            print(name, mode, delta, out["peak_slots"], oracle == out["tokens"], flush=True)
            del engine
        result["workloads"][name] = dict(oracle=oracle, runs=runs,
                                         lengths=[len(q.ids) for q in jobs])
    return result


if __name__ == "__main__":
    main(run)

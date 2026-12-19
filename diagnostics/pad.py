"""Matched group test in memory. No changes to serving files or admission logic in production."""

from pathlib import Path
from time import perf_counter_ns as clock

import torch
from lab_inputs import init, js, snap

from online.design import design
from online.engine import Scheduler
from online.transport import Job


@torch.inference_mode()
def measure():
    m, keys, jobs, oracle = init()
    eng = Scheduler(m, "whole")

    def trial(groups):
        eng.active.clear()
        eng.pool.reset()
        eng.last_prefill = False
        copies = {k: Job(**jobs[k]) for g in groups for k in g}
        torch.cuda.synchronize()
        t0 = clock()
        for g in groups:
            for k in g:
                eng.add(copies[k])
            # For this diagnostic only, issue both prefill calls before starting joint decode.
            eng.last_prefill = False
            eng.step()
        first = clock()
        while eng.active:
            eng.step()
        last = clock()
        assert all(x.tokens == oracle[k] for k, x in copies.items())
        return dict(
            prefill=(first - t0) / 1e6,
            complete=(last - t0) / 1e6,
            counts=[len(v.tokens) for v in copies.values()],
            verified=len(copies),
        )

    out = []
    for seed, load, subset, _, _ in design(keys):
        if load != "high":
            continue
        sm = [k for k in subset if not k.endswith("-manual")][:3]
        lg = [k for k in subset if k.endswith("-manual")]
        assert len(sm) == 3 and len(lg) == 1
        plans = {"mixed": [sm + lg], "grouped": [sm, lg]}
        if not out:
            for p in plans.values():
                trial(p)
        lengths = [len(jobs[k]["ids"]) for k in sm + lg]
        for rep in range(2):
            order = list(plans) if (seed + rep) % 2 else list(reversed(plans))
            r = dict(
                seed=seed,
                rep=rep,
                keys=sm + lg,
                lengths=lengths,
                slots_mixed=max(lengths) * 4,
                slots_grouped=3 * max(lengths[:3]) + lengths[-1],
            )
            for k in order:
                r[k] = trial(plans[k])
            out.append(r)
            print(
                seed,
                rep,
                lengths,
                [(k, round(r[k]["prefill"], 2), round(r[k]["complete"], 2)) for k in plans],
            )
            js("padding.json", out)
    print("paired run done", snap())
    attribute(m, keys, jobs, oracle, eng)


@torch.inference_mode()
def attribute(m, keys, jobs, oracle, eng):
    """Mark repeat_kv independently so it cannot be conflated with a paged gather."""
    from collections import Counter

    import torch.nn.functional as f
    import transformers.integrations.sdpa_attention as a
    from torch.profiler import ProfilerActivity, profile, record_function

    orig, sd = a.repeat_kv, f.scaled_dot_product_attention

    def mark(fn, tag):
        def wrapper(*args, **kwargs):
            with record_function("component:" + tag):
                return fn(*args, **kwargs)

        return wrapper

    a.repeat_kv = mark(orig, "repeat_kv")
    f.scaled_dot_product_attention = mark(sd, "sdpa")
    eng.pool.update = mark(eng.pool.update, "cache")
    subset = next(design(keys))[2]
    long = [k for k in subset if k.endswith("-manual")]
    short = [k for k in subset if not k.endswith("-manual")]
    cases = {
        "short1": short[:1],
        "long1": long,
        "short4": short[:4],
        "mixed4": long + short[:3],
    }
    out = []
    try:
        for rep in range(2):
            for name, keys1 in cases.items():
                eng.active.clear()
                eng.pool.reset()
                eng.last_prefill = False
                copies = {k: Job(**jobs[k]) for k in keys1}
                for v in copies.values():
                    eng.add(v)
                eng.step()
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                    eng.step()
                    torch.cuda.synchronize()
                assert all(v.tokens == oracle[k][:2] for k, v in copies.items())
                bins = Counter()
                cts = Counter()
                ops = Counter()
                for event in pr.events():
                    if not event.kernels:
                        continue
                    p = event
                    cat = "other"
                    while p:
                        if p.name.startswith("component:"):
                            cat = p.name.split(":")[-1]
                            break
                        p = p.cpu_parent
                    for ker in event.kernels:
                        bins[cat] += ker.duration
                        cts[cat] += 1
                        ops[cat + "/" + event.name] += ker.duration
                print(
                    name,
                    rep,
                    dict(cts),
                    {k: round(v * 100 / sum(bins.values()), 2) for k, v in bins.items()},
                )
                out.append(dict(work=name, rep=rep, kernel_us=bins, counts=cts, ops=ops))
                js("kv-attribution.json", out)
    finally:
        a.repeat_kv = orig
        f.scaled_dot_product_attention = sd
    print("done", snap())


if __name__ == "__main__":
    old = Path("lab-env.json").read_bytes()
    try:
        measure()
    finally:
        Path("lab-env.json").write_bytes(old)

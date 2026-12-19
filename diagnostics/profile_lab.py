"""Run with the original lab stack. No changes to its source. All profiling is out of timing."""

import collections
import json
import random
import statistics
import sys
from time import perf_counter_ns as clock

import torch
from lab_inputs import init, js, snap
from torch.profiler import ProfilerActivity, profile, record_function

from online.design import design
from online.engine import Scheduler
from online.transport import Job, Server, replay


class SkipUnused(Scheduler):
    """Benchmark ablation. Only suppress LM head and host read if ALL prefill rows incomplete."""

    @torch.inference_mode()
    def step(self):
        pre = {}
        dec = {}
        for key, job in self.active.items():
            if job.tokens:
                dec[key] = [job.tokens[-1]]
            else:
                i = self.pool.table.length.get(key, 0)
                pre[key] = job.ids[i : i + self.chunk]
        first = bool(pre) and (not dec or not self.last_prefill)
        batch = pre if first else dec
        args = self.pool.prepare_chunk(batch)
        self.last_prefill = first
        if first and all(self.pool.table.length[k] < len(self.active[k].ids) for k in batch):
            self.discarded += 1
            args.pop("logits_to_keep")
            self.model.model(**args)
            return
        tokens = self.model(**args).logits[:, -1].argmax(dim=-1).tolist()
        for k, t in zip(batch, tokens, strict=True):
            j = self.active[k]
            if first and self.pool.table.length[k] < len(j.ids):
                continue
            j.tokens.append(t)
            done = len(j.tokens) == j.limit or t in self.stops
            if done:
                self.release(k)
            j.emit(t, done)


@torch.inference_mode()
def run_http(model, keys, jobs, oracle):
    choices = {
        "whole": Scheduler(model, "whole"),
        "c128": Scheduler(model, "c128"),
        "skip128": SkipUnused(model, "c128"),
    }
    rng = random.Random(2189)
    traces = [s for s in design(keys) if s[1] in ("high", "burst")]
    warm = [dict(jobs[k], limit=2) for k in traces[0][2][:2]]
    for eng in choices.values():
        eng.discarded = 0
        with Server(eng) as serv:
            assert not any("error" in r for r in replay(serv.server_address, warm, [0, 15]))
    with open("http-local.jsonl", "x", encoding="utf8") as f:
        for seed, name, subset, offsets, _ in traces:
            for p in rng.sample(list(choices), len(choices)):
                eng = choices[p]
                eng.discarded = 0
                with Server(eng) as serv:
                    rows = replay(serv.server_address, [jobs[k] for k in subset], offsets)
                errors = [
                    r["key"]
                    for r in rows
                    if r.get("tokens") != oracle[r["key"]] or "error" in r
                ]
                print(seed, name, p, eng.discarded, errors)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            load=name,
                            policy=p,
                            rows=rows,
                            errors=errors,
                            skip=eng.discarded,
                        )
                    ),
                    file=f,
                    flush=True,
                )
                assert not errors, errors
    print("http done", snap())


@torch.inference_mode()
def run_profile(model, keys, jobs, oracle):
    # Instrument kernels outside timing. No sums of inclusive parent/child times.
    import torch.nn.functional as F

    original = F.scaled_dot_product_attention
    calls = []

    def reg(name):
        def hook(mod, args):
            ctx = record_function(name)
            ctx.__enter__()
            calls.append(ctx)

        def post(mod, args, out):
            calls.pop().__exit__(None, None, None)

        return hook, post

    def sdpa(*args, **kwargs):
        with record_function("part:sdpa"):
            return original(*args, **kwargs)

    rng = random.Random(8092)
    subset = next(design(keys))[2]
    tiny = [k for k in subset if not k.endswith("manual")][:4]
    long = next(k for k in subset if k.endswith("manual"))
    mixes = {"short1": tiny[:1], "long1": [long], "short4": tiny, "mixed4": [long] + tiny[:3]}
    eng = Scheduler(model, "whole")

    def prep(ids):
        eng.active.clear()
        eng.pool.reset()
        eng.last_prefill = False
        for k in ids:
            eng.add(Job(**jobs[k]))

    def solve(ids):
        prep(ids)
        while eng.active:
            eng.step()

    def check(copies):
        assert all(j.tokens == oracle[k][: len(j.tokens)] for k, j in copies.items())

    for ids in mixes.values():
        solve(ids)
    print("timing warmed", snap())
    log = []
    for rep in range(8):
        for mix in rng.sample(list(mixes), len(mixes)):
            ids = mixes[mix]
            prep(ids)
            copies = dict(eng.active)
            steps = []
            while eng.active:
                a = clock()
                eng.step()
                b = clock()
                steps.append((b - a) / 1e6)
            check(copies)
            log.append(
                dict(
                    rep=rep,
                    work=mix,
                    input_lengths=[len(jobs[k]["ids"]) for k in ids],
                    prefill=steps[0],
                    decode=steps[1:],
                    output=[j.tokens for j in copies.values()],
                )
            )
    js("lab-times.json", log)
    print(
        "timings",
        [
            (
                k,
                round(
                    statistics.median(v for r in log if r["work"] == k for v in r["decode"]), 3
                ),
            )
            for k in mixes
        ],
    )
    hooks = []
    for name, mod in model.named_modules():
        if name == "lm_head":
            part = "head"
        elif name.endswith(".mlp"):
            part = "mlp"
        elif name.endswith(("q_proj", "k_proj", "v_proj", "o_proj")):
            part = "qkvo"
        else:
            continue
        pre, post = reg("part:" + part)
        hooks.extend([mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)])
    F.scaled_dot_product_attention = sdpa

    def marked(old, name):
        def inner(*a, **kw):
            with record_function("part:" + name):
                return old(*a, **kw)

        return inner

    eng.pool.prepare_chunk = marked(eng.pool.prepare_chunk, "prepare")
    eng.pool.update = marked(eng.pool.update, "cache")

    def profile_one(mix, phase):
        ids = mixes[mix]
        prep(ids)
        copies = dict(eng.active)
        if phase == "decode":
            eng.step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
            for i in range(1):
                eng.step()
            torch.cuda.synchronize()
        check(copies)
        bins = collections.Counter()
        counts = collections.Counter()
        names = collections.Counter()
        ops = collections.Counter()
        device_us = 0
        for event in pr.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                device_us += event.device_time_total
            if not event.kernels:
                continue
            cat = "other"
            parent = event
            while parent:
                if parent.name.startswith("part:"):
                    cat = parent.name[5:]
                    break
                parent = parent.cpu_parent
            if cat == "cache" and event.name in ("aten::index_select", "aten::gather"):
                cat = "index_select"
            if cat == "other" and "argmax" in event.name:
                cat = "argmax"
            for ker in event.kernels:
                bins[cat] += ker.duration
                counts[cat] += 1
                names[ker.name] += ker.duration
                ops[event.name] += ker.duration
        total = sum(bins.values())
        print(
            "profile",
            mix,
            phase,
            "kernels",
            sum(counts.values()),
            round(total),
            round(device_us),
            {k: round(v * 100 / total, 1) for k, v in bins.items() if v > 0},
        )
        return dict(
            work=mix,
            phase=phase,
            steps=1,
            kernel_us=bins,
            counts=counts,
            device_event_us=device_us,
            attributed_us=total,
            ops=ops.most_common(30),
            names=names.most_common(12),
        )

    out = []
    for mix in ["short1", "long1", "short4", "mixed4"]:
        for phase in ["prefill", "decode"]:
            out.append(profile_one(mix, phase))
            js("lab-profiler.json", out)
    for h in hooks:
        h.remove()
    F.scaled_dot_product_attention = original
    print("profile done", snap())


if __name__ == "__main__":
    model, keys, jobs, oracle = init()
    if "profile" in sys.argv:
        run_profile(model, keys, jobs, oracle)
    if "http" in sys.argv:
        run_http(model, keys, jobs, oracle)

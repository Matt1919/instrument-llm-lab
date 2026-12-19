"""Use the unchanged loopback server. Randomise the implementations inside each trace."""

import random
import time

import torch

from online.transport import Job, Server, replay

from .validate import first_diff


def counters(engine):
    return getattr(engine.model, "calls", 0), getattr(engine.model, "replays", 0)


def stream(engine, first, case):
    jobs = [first["jobs"][k] for k in case["keys"]]
    start, replays = counters(engine)
    with Server(engine) as server:
        rows = replay(server.server_address, jobs, case["offsets"])
    engine.pool.table.check()
    if engine.active or engine.pool.table.length:
        raise RuntimeError("undrained worker")
    end, finish = counters(engine)
    for r in rows:
        r["diff"] = first_diff(r["tokens"], first["oracle"][r["key"]])
    return dict(rows=rows, calls=end - start, replays=finish - replays)


def trace_order(engines, cases):
    rng = random.Random(90210)
    for case in cases:
        for method in rng.sample(list(engines), len(engines)):
            yield method, case


def block(engine, first, keys, steps=10):
    """Decode an existing batch. Stop recording if any sequence emits EOS early."""
    jobs = [Job(**first["jobs"][k]) for k in keys]
    for job in jobs:
        engine.add(job)
    engine.step()
    torch.cuda.synchronize()
    before, graphs = counters(engine)
    start = time.perf_counter_ns()
    for _ in range(steps):
        if len(engine.active) != len(keys):
            raise RuntimeError("different decode length")
        engine.step()
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    end, completed = counters(engine)
    for j in jobs:
        if j.tokens != first["oracle"][j.key][: steps + 1]:
            raise AssertionError((j.key, j.tokens))
        if j.key in engine.active:
            engine.release(j.key)
    return dict(ms=ms, calls=end - before, replays=completed - graphs)


def timed_blocks(engines, first, rounds=7):
    rng = random.Random(78112)
    for name, keys in [
        ("short", ["T05", "R07", "R06", "T10"]),
        ("mixed", ["R08-manual", "T05", "R06", "T10"]),
    ]:
        for rep in range(rounds):
            for m in rng.sample(list(engines), len(engines)):
                yield dict(
                    method=m,
                    case=name,
                    keys=keys,
                    rep=rep,
                    steps=10,
                    **block(engines[m], first, keys),
                )

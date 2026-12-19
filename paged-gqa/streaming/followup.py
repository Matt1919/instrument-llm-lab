"""Paired HTTP experiment and a separate test of just the first token."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import transformers
from timing import env

from online.transport import Job

from .cases import BATCHES, METHODS, schedules
from .measure import stream, trace_order
from .packed import create
from .run import sources
from .validate import check_paths, reference
from .workload import load, read_trace, save, warm


def first_step(engine, first, keys):
    jobs = [Job(**first["jobs"][k]) for k in keys]
    for job in jobs:
        engine.add(job)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    engine.step()
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - start) / 1e6
    for j in jobs:
        if j.tokens != first["oracle"][j.key][:1]:
            raise AssertionError(j.key)
        if j.key in engine.active:
            engine.release(j.key)
    return ms


def fixed_inputs(engines, first):
    rng = random.Random(4431)
    for name, keys in BATCHES.items():
        for engine in engines.values():
            first_step(engine, first, keys)
        for rep in range(7):
            for method in rng.sample(list(engines), len(engines)):
                ms = first_step(engines[method], first, keys)
                yield dict(case=name, method=method, keys=keys, ms=ms, rep=rep)


def instrument(engine, first, case):
    engine.pool.shapes.clear()
    row = stream(engine, first, case)
    row["prompts"] = engine.pool.shapes.copy()
    return row


@torch.inference_mode()
def main(args):
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    first, _ = read_trace()
    cases = list(schedules(first["jobs"]))
    meta = dict(
        env=env(),
        transformers=transformers.__version__,
        weights=first["env"]["weights"],
        files=sources(),
        cases=cases,
        methods=list(METHODS),
        warmup={},
    )
    save(out / "meta.json", meta)
    model = load(args.model, first)
    extra = reference(model, first)
    check = dict(native=extra, paths={})
    engines = {}
    for method in METHODS:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        engine = create(model, method)
        seconds = warm(engine, method, first)
        meta["warmup"][method] = dict(
            seconds=seconds,
            additional_bytes=torch.cuda.memory_allocated() - before,
            peak_increment=torch.cuda.max_memory_allocated() - before,
        )
        save(out / "meta.json", meta)
        result = check_paths(engine, first, extra)
        check["paths"][method] = result
        save(out / "validation.json", check)
        print(method, "warm", round(seconds, 2), "differences", result["errors"])
        if result["errors"]:
            raise RuntimeError("inspect trajectory disagreement")
        engines[method] = engine
    for engine in engines.values():
        pre = stream(engine, first, dict(keys=["T01"], offsets=[0]))
        if any("error" in r or r["diff"] is not None for r in pre["rows"]):
            raise RuntimeError(pre)
    with (out / "http.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for method, case in trace_order(engines, cases):
            stats = instrument(engines[method], first, case)
            record = dict(method=method, seed=case["seed"], load=case["load"], **stats)
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
            f.flush()
            problems = [
                r["key"] for r in stats["rows"] if r["diff"] is not None or "error" in r
            ]
            print(
                method, case["seed"], case["load"], stats["prompts"], "errors", problems
            )
    with (out / "prefill.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for record in fixed_inputs(engines, first):
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
            f.flush()
    print("Timing complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

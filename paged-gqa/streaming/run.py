"""Run from paged-gqa with the parent repository on PYTHONPATH."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
import transformers
from timing import env

from .backend import METHODS, build
from .measure import stream, timed_blocks, trace_order
from .validate import check_paths, reference
from .workload import TRACE, load, read_trace, save, warm


def sources():
    base = TRACE.parents[1]
    files = [
        *Path(__file__).parent.glob("*.py"),
        *(
            base / key
            for key in (
                "paged-gqa/paged_gqa.py",
                "paged-gqa/timing.py",
                "online/transport.py",
                "serving/runtime.py",
                "online/engine.py",
                "serving/pages.py",
                "online/http.jsonl",
            )
        ),
    ]
    return {
        str(f.resolve().relative_to(base).as_posix()): hashlib.sha256(
            f.read_bytes()
        ).hexdigest()
        for f in sorted(files)
    }


@torch.inference_mode()
def main(args):
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    first, cases = read_trace()
    meta = dict(
        env=env(),
        transformers=transformers.__version__,
        weights=first["env"]["weights"],
        files=sources(),
        cases=cases,
        methods=list(args.methods),
        warmup={},
    )
    save(out / "meta.json", meta)
    model = load(args.model, first)
    extra = reference(model, first)
    print("Native outputs", {k: len(t) for k, t in extra.items()})
    check = dict(native=extra, paths={})
    engines = {}
    for method in args.methods:
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        engine = build(model, method)
        warm_s = warm(engine, method, first)
        meta["warmup"][method] = dict(
            seconds=warm_s,
            additional_bytes=torch.cuda.memory_allocated() - before,
            peak_increment=torch.cuda.max_memory_allocated() - before,
        )
        save(out / "meta.json", meta)
        observation = check_paths(engine, first, extra)
        check["paths"][method] = observation
        save(out / "validation.json", check)
        print(
            method,
            "warm",
            round(warm_s, 2),
            "s, allocated",
            round(torch.cuda.memory_allocated() / 2**20),
            "MiB, reused",
            observation["reused"],
            "differences",
            observation["errors"],
        )
        if any(k.startswith(("archive/", "survivors/")) for k in observation["errors"]):
            raise RuntimeError("inspect archived-sequence disagreement before timing")
        if args.check_only:
            del engine
        else:
            engines[method] = engine
    if args.check_only:
        return
    # Warm the loopback path, including the worker-thread context.
    for name, engine in engines.items():
        pre = stream(engine, first, dict(keys=["T01"], offsets=[0]))
        if any("error" in r or r["diff"] is not None for r in pre["rows"]):
            raise RuntimeError(pre)
    with (out / "http.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for method, case in trace_order(engines, cases):
            stats = stream(engines[method], first, case)
            record = dict(method=method, seed=case["seed"], load=case["load"], **stats)
            log.write(json.dumps(record, separators=(",", ":")) + "\n")
            log.flush()
            problems = [
                r["key"] for r in stats["rows"] if r["diff"] is not None or "error" in r
            ]
            print(
                method,
                case["seed"],
                case["load"],
                stats["replays"],
                stats["calls"],
                "errors",
                problems,
            )
    with (out / "blocks.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for item in timed_blocks(engines, first):
            log.write(json.dumps(item, separators=(",", ":")) + "\n")
            log.flush()
    print("Timing complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    main(parser.parse_args())

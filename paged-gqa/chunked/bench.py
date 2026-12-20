"""One process per worker. Timed calls use the published transport, clock and fixtures."""

import argparse
from contextlib import nullcontext
import random
from pathlib import Path
from time import perf_counter

from versus.runner import (
    BATCHES,
    Graphs,
    append,
    block,
    digest,
    environment,
    fixed,
    http,
    read_trace,
    save,
    setup,
    torch,
    traces,
)
from versus.diagnose import interfere
from .layout import BUDGET, CAPS


def init(name, path, first):
    if name == "vllm":
        return setup(name, path, first)
    if name == "mixed":
        from mixed.bench import fixture

        return fixture(path, first)
    from streaming.workload import load
    from .engine import Worker

    engine = Worker(load(path, first), shared=name != "private")
    engine.prepare(first)
    return engine, dict(
        method=name,
        pages=engine.pool.table.count,
        kv_bytes=engine.pool.storage.nbytes,
        captures=[
            list(k) for k, v in engine.model.states.items() if v.graph is not None
        ],
        prompt_caps=list(CAPS),
        budget=BUDGET,
    )


def stats(worker):
    pools = {v.graph.pool() for v in getattr(worker, "buckets", {}).values()}
    return dict(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        graph_pools=len(pools),
    )


def run(args):
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    f, _ = read_trace()
    meta = dict(
        engine=args.engine,
        run=args.run,
        env=environment(args.model, f),
        sources={
            k: digest(Path(__file__).with_name(k))
            for k in ("attention.py", "layout.py", "engine.py", "bench.py")
        },
        controls={
            k: digest(Path(__file__).resolve().parents[1] / k)
            for k in (
                "versus/diagnose.py",
                "mixed/bench.py",
                "mixed/attention.py",
                "mixed/layout.py",
                "mixed/engine.py",
            )
        },
    )
    start = perf_counter()
    worker, cfg = init(args.engine, args.model, f)
    meta.update(config=cfg, setup_s=perf_counter() - start)
    if cfg["pages"] != 512 or cfg["kv_bytes"] != 224 * 2**20:
        raise RuntimeError("wrong cache budget")
    cases = traces(f["jobs"], args.run)
    with Graphs() as graphs:
        for shape in BATCHES:
            sample = block(worker, f, shape, -1, graphs)
            if sample["errors"] or sample["replays"] != 10:
                raise RuntimeError(sample)
        for name in ("burst", "high"):
            case = next(c for c in cases if c["load"] == name)
            sample = http(worker, f, case, graphs)
            if sample["errors"] or not sample["replays"]:
                raise RuntimeError(sample)
        meta.update(**stats(worker), warm_replays=graphs.count)
        print("Warmed", args.engine, meta["graph_pools"], meta["reserved"] // 2**20)
        save(path / "meta.json", meta)
        if args.engine == "private":
            return
        torch.cuda.reset_peak_memory_stats()
        with (path / "http.jsonl").open("x", encoding="utf8", newline="\n") as log:
            for c in cases:
                if args.engine != "vllm":
                    worker.stats.clear()
                row = http(worker, f, c, graphs)
                if args.engine != "vllm":
                    row["admission"] = dict(worker.stats)
                append(log, row)
                if row["errors"] or not row["replays"]:
                    raise RuntimeError(row)
        meta.update(
            peak_http=torch.cuda.max_memory_allocated(),
            reserved_http=torch.cuda.max_memory_reserved(),
        )
        print("HTTP complete")
        for events, file in ((False, "fixed.jsonl"), (True, "events.jsonl")):
            with (path / file).open("x", encoding="utf8", newline="\n") as log:
                for shape, rep in fixed(args.run):
                    if events and rep >= 3:
                        continue
                    row = block(worker, f, shape, rep, graphs, events)
                    append(log, row)
                    if row["errors"] or row["replays"] != 10:
                        raise RuntimeError(row)
        meta.update(
            peak_reserved=torch.cuda.max_memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
        )
        save(path / "meta.json", meta)
        schedule = random.Random(349 + args.run)
        with (path / "arrivals.jsonl").open("x", encoding="utf8", newline="\n") as log:
            for rep in range(-1, 12):
                for kind in schedule.sample(["none", "short", "long"], 3):
                    row = interfere(worker, f, kind, rep, graphs)
                    if rep >= 0:
                        append(log, row)
                    if not row["correct"]:
                        raise RuntimeError(row)
        print("Verified", args.engine, args.run, graphs.count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--engine", choices=["vllm", "mixed", "chunked", "private"], required=True
    )
    p.add_argument("--run", type=int, choices=[1, 2], required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with nullcontext() if args.engine == "vllm" else torch.inference_mode():
        run(args)

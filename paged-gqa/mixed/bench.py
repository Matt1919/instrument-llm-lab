"""Exercise the new worker under the previous study's unchanged transport and clocks."""

import argparse
from pathlib import Path
import time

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
    torch,
    traces,
)
from streaming.workload import load
from .engine import Worker
from .layout import CAPS


def fixture(model, first):
    engine = Worker(load(model, first))
    engine.prepare(first)
    cfg = dict(
        method="mixed",
        pages=engine.pool.table.count,
        kv_bytes=engine.pool.storage.nbytes,
        captures=[
            list(k) for k, v in engine.model.states.items() if v.graph is not None
        ],
        prompt_caps=list(engine.buckets),
    )
    if (
        cfg["pages"] != 512
        or cfg["kv_bytes"] != 224 * 2**20
        or tuple(engine.buckets) != CAPS
    ):
        raise RuntimeError(cfg)
    return engine, cfg


@torch.inference_mode()
def execute(args):
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    first, _ = read_trace()
    sources = {
        name: digest(Path(__file__).with_name(name))
        for name in ("attention.py", "layout.py", "engine.py", "bench.py")
    }
    meta = dict(
        engine="mixed",
        run=args.run,
        env=environment(args.model, first),
        mixed_sources=sources,
    )
    start = time.perf_counter()
    worker, cfg = fixture(args.model, first)
    meta.update(config=cfg, setup_s=time.perf_counter() - start)
    save(path / "meta.json", meta)
    cases = traces(first["jobs"], args.run)
    with Graphs() as g:
        for shape in BATCHES:
            row = block(worker, first, shape, -1, g)
            print("Warm-up", row)
            if row["errors"] or row["replays"] != 10:
                raise RuntimeError(row)
        for load_name in ("burst", "high"):
            case = next(c for c in cases if c["load"] == load_name)
            trial = http(worker, first, case, g)
            if trial["errors"] or not trial["replays"]:
                raise RuntimeError(trial)
        meta.update(allocated=torch.cuda.memory_allocated(), warm_replays=g.count)
        save(path / "meta.json", meta)
        torch.cuda.reset_peak_memory_stats()
        with (path / "http.jsonl").open("x", encoding="utf8", newline="\n") as log:
            for case in cases:
                worker.stats.clear()
                sample = http(worker, first, case, g)
                sample["admission"] = dict(worker.stats)
                append(log, sample)
                print(
                    args.engine,
                    args.run,
                    case["seed"],
                    case["load"],
                    sample["replays"],
                    sample["errors"],
                )
        meta.update(peak_http=torch.cuda.max_memory_allocated())
        save(path / "meta.json", meta)
        for events, name in [(False, "fixed"), (True, "events")]:
            with (path / (name + ".jsonl")).open(
                "x", encoding="utf8", newline="\n"
            ) as log:
                for shape, rep in fixed(args.run):
                    if events and rep >= 3:
                        break
                    row = block(worker, first, shape, rep, g, events)
                    append(log, row)
                    if row["errors"] or row["replays"] != 10:
                        raise RuntimeError(row)
        print("Completed", args.engine, args.run, g.count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=["mixed"], default="mixed")
    parser.add_argument("--run", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output", type=Path, required=True)
    execute(parser.parse_args())

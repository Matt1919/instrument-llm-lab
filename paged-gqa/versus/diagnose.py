"""Deterministic arrival tests and a local fixed-address prefill sensitivity check."""

import argparse
import random
from time import perf_counter_ns as now
from pathlib import Path

from .runner import (
    BATCHES,
    Graphs,
    Job,
    append,
    block,
    environment,
    read_trace,
    save,
    setup,
    torch,
    digest,
)

OLD = ("T05", "R07", "T10")
NEW = {"none": None, "short": "T08", "long": "R08-manual"}


def interfere(engine, first, kind, rep, graphs):
    old = [Job(**dict(first["jobs"][k], limit=4)) for k in OLD]
    new = Job(**dict(first["jobs"][NEW[kind]], limit=2)) if NEW[kind] else None
    for job in old:
        engine.add(job)
    engine.step()
    engine.step()
    if [len(j.tokens) for j in old] != [2] * 3:
        raise RuntimeError("starting point")
    torch.cuda.synchronize()
    steps = []
    arrival = advance = None
    before = graphs.count
    start = now()
    if new:
        engine.add(new)
    while advance is None or (new and arrival is None):
        engine.step()
        elapsed = (now() - start) / 1e6
        olds = [len(j.tokens) - 2 for j in old]
        fresh = len(new.tokens) if new else 0
        steps.append([elapsed, olds, fresh])
        if advance is None and min(olds) >= 1:
            advance = elapsed
        if fresh and arrival is None:
            arrival = elapsed
        if len(steps) > 5:
            raise RuntimeError("no progress")
    replayed = graphs.count - before
    while engine.active:
        engine.step()
    jobs = old + ([new] if new else [])
    return dict(
        kind=kind,
        rep=rep,
        steps=steps,
        replays=replayed,
        existing_ms=advance,
        new_ms=arrival,
        correct=all(j.tokens == first["oracle"][j.key][: j.limit] for j in jobs),
    )


def fixed_prompt(engine, first, shape, rng):
    from streaming.packed import Prompt

    pool = engine.pool.pool
    model = engine.model.model
    batch = {k: first["jobs"][k]["ids"] for k in BATCHES[shape]}
    expected = [first["oracle"][k][0] for k in batch]
    if pool.table.length:
        raise RuntimeError("expected an empty cache")
    prompt = Prompt(pool, batch)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            logits = prompt.forward(model).logits
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = prompt.forward(model).logits
        graph.replay()
        stream.synchronize()
        if not torch.equal(captured.argmax(-1), logits.argmax(-1)):
            raise AssertionError("warmup")
        for rep in range(11):
            for arm in rng.sample(["eager", "graph"], 2):
                stream.synchronize()
                start = now()
                if arm == "eager":
                    out = prompt.forward(model).logits
                else:
                    graph.replay()
                    out = captured
                sent = now()
                stream.synchronize()
                done = now()
                tokens = out[:, 0].argmax(-1).tolist()
                yield dict(
                    shape=shape,
                    arm=arm,
                    rep=rep,
                    submit_ms=(sent - start) / 1e6,
                    wall_ms=(done - start) / 1e6,
                    tokens=tokens,
                    correct=expected == tokens,
                )
    for k in batch:
        pool.table.release(k)
    pool.table.check()


def main(args):
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    first, _ = read_trace()
    meta = dict(
        engine=args.engine,
        env=environment(args.model, first),
        diagnostic=digest(Path(__file__)),
    )
    engine, cfg = setup(args.engine, args.model, first)
    save(path / "meta.json", dict(meta, config=cfg))
    rng = random.Random(3625)
    with Graphs() as graphs:
        for k in BATCHES:
            row = block(engine, first, k, -1, graphs)
            if row["errors"] or row["replays"] != 10:
                raise RuntimeError(row)
        for kind in NEW:
            print("warm", interfere(engine, first, kind, -1, graphs))
        with (path / "arrival.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for i in range(12):
                for kind in rng.sample(list(NEW), 3):
                    append(f, interfere(engine, first, kind, i, graphs))
    if args.engine == "local":
        with (path / "capture.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for shape in BATCHES:
                for item in fixed_prompt(engine, first, shape, rng):
                    append(f, item)
                print("fixed", shape)
    print("Complete", args.engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=["local", "vllm"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.engine == "local":
        with torch.inference_mode():
            main(args)
    else:
        main(args)

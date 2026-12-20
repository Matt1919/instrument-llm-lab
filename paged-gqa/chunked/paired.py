"""Within-process sensitivity test. Do not use the two-worker memory footprint for comparison."""

import argparse
from pathlib import Path
import random

from versus.runner import Graphs, block, digest, environment, read_trace, torch, save
from versus.diagnose import interfere
from mixed.engine import Worker as Previous
from online.transport import Server
from streaming.serve import probe
from streaming.workload import load
from .engine import Worker
from .layout import BUDGET, CONTEXT


@torch.inference_mode()
def main(args):
    f, _ = read_trace()
    m = load(args.model, f)
    workers = {"mixed": Previous(m), "chunked": Worker(m)}
    for name, w in workers.items():
        w.prepare(f)
        print("Prepared", name)
    trial = random.Random(8305)
    order = [True, False] * 10
    trial.shuffle(order)
    rows = []
    with Graphs() as g:
        for i, swap in enumerate([False, *order], start=-1):
            single = {}
            inject = {}
            for key in reversed(workers) if swap else workers:
                w = workers[key]
                if key == "chunked":
                    w.budget = BUDGET
                r = block(w, f, "long1", i, g)
                if r["errors"] or r["replays"] != 10:
                    raise RuntimeError(r)
                single[key] = r
            for key in trial.sample(["mixed", "chunked", "whole"], 3):
                w = workers["mixed"] if key == "mixed" else workers["chunked"]
                if key != "mixed":
                    w.budget = CONTEXT if key == "whole" else BUDGET
                r = interfere(w, f, "long", i, g)
                if not r["correct"]:
                    raise RuntimeError(r)
                inject[key] = r
            if i >= 0:
                rows.append(dict(rep=i, single=single, inject=inject))
    w = workers["chunked"]
    w.budget = BUDGET
    with Server(w) as server:
        health = probe(server, f)
    save(
        args.output,
        dict(
            env=environment(args.model, f),
            code=digest(Path(__file__)),
            trials=rows,
            probe=health,
        ),
    )
    print("Paired trials and endpoint passed", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())

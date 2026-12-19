"""Single-worker loopback server and optional startup / bucket checks."""

import argparse
import json
from collections import deque
from http.client import HTTPConnection
from pathlib import Path

import torch

from online.transport import Server, replay

from .backend import METHODS
from .packed import create
from .validate import native
from .workload import load, read_trace, run, save, warm

OPTIONS = (*METHODS, "graph-packed-folded", "graph-packed-single", "graph-packed-split")


def boundary_probe(engine, model, trace):
    """Cross the warm/cold boundary in both directions, with live neighbours."""
    source = trace["jobs"]["R07"]["ids"]
    jobs = []
    for size in (511, 1023, 1791, 2046):
        # Preserve the chat template. Truncating a manual mid-conversation can
        # produce an immediate EOS and leave the transition untested.
        ids = source[:3] + [220] * (size - len(source)) + source[3:]
        jobs.append(dict(key=str(size), ids=ids, limit=3))
    expected = {j["key"]: native(model, j, j["limit"], trace["eos"]) for j in jobs}
    report = []
    small = [dict(trace["jobs"][k], limit=3) for k in ("T05", "T10", "R06")]
    for i, job in enumerate(jobs):
        batch = small + [job] if i % 2 else [job] + small
        before = getattr(engine.model, "replays", 0)
        actual = run(engine, batch)
        target = {j["key"]: trace["oracle"][j["key"]][:3] for j in small}
        target[job["key"]] = expected[job["key"]]
        if actual != target or len(engine.pool.table.free) != 512:
            raise RuntimeError((target, actual))
        report.append(
            dict(
                order=list(actual),
                tokens=actual,
                replays=getattr(engine.model, "replays", 0) - before,
            )
        )
    if any(len(t) != 3 for t in expected.values()):
        raise RuntimeError(f"early EOS prevented a boundary test {expected}")
    if getattr(engine.model, "captured", False):
        if [r["replays"] for r in report] != [1, 1, 1, 0]:
            raise RuntimeError("unexpected replay count")
        for cap in (1024, 2048):
            state = engine.model.states.get((4, cap))
            if state is None or state.graph is not None:
                raise RuntimeError(f"missing eager fallback for {cap}")
    return report


def probe(server, trace):
    conn = HTTPConnection(*server.server_address, timeout=10)
    try:
        conn.request("POST", "/generate", json.dumps(dict(ids=[0] * 2048, limit=2)))
        response = conn.getresponse()
        if response.status != 400:
            raise RuntimeError(response.status)
        response.read()
    finally:
        conn.close()
    rows = replay(
        server.server_address, [trace["jobs"][k] for k in ("R07", "T01")], [0, 0]
    )
    for row in rows:
        if "error" in row or row["tokens"] != trace["oracle"][row["key"]]:
            raise RuntimeError(row)
    return {r["key"]: r["tokens"] for r in rows}


@torch.inference_mode()
def main(args):
    first, _ = read_trace()
    model = load(args.model, first)
    engine = create(model, args.method)
    # Discard instrumentation for long-lived servers.
    engine.pool.shapes = deque(maxlen=0)
    warm(engine, args.method, first)
    report = dict(method=args.method, weights=first["env"]["weights"])
    if args.check:
        report["boundary"] = boundary_probe(engine, model, first)
    with Server(engine, args.port) as server:
        report["health"] = probe(server, first)
        if args.check:
            if args.output:
                save(args.output, report)
            print("Boundary, release, invalid HTTP request and replay checks passed")
            return
        print(
            f"{args.method} serving http://127.0.0.1:{server.server_port}/generate",
            flush=True,
        )
        try:
            while not server.halt.wait(0.5):
                if server.failure:
                    raise server.failure
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--method", choices=OPTIONS, default="graph-packed-split")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())

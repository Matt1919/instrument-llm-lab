"""Recheck both follow-ups and the descriptive thresholds used in the report."""

import csv
import io
import random
from hashlib import sha256
from statistics import median

from online.check import lines, require
from .analysis import read
from .design import BATCHES, HERE, TRACE


def diagnostics(path, env):
    summary = {}
    first = lines(TRACE)[0]
    for name in ("local", "vllm"):
        folder = path / (name + "-diag")
        meta = read(folder / "meta.json")
        require(meta["env"] == env and meta["engine"] == name, "diagnostic environment")
        require(
            meta["config"] == read(path / (name + "1") / "meta.json")["config"],
            "configuration",
        )
        require(
            meta["diagnostic"]
            == sha256((HERE / "diagnose.py").read_bytes()).hexdigest(),
            "diagnostic source",
        )
        rows = lines(folder / "arrival.jsonl")
        rng = random.Random(3625)
        order = [
            (k, i) for i in range(12) for k in rng.sample(["none", "short", "long"], 3)
        ]
        require([(r["kind"], r["rep"]) for r in rows] == order, "arrival order")
        for row in rows:
            steps = row["steps"]
            require(
                row["correct"]
                and next(t for t, old, _ in steps if min(old) > 0)
                == row["existing_ms"],
                "existing request",
            )
            if row["kind"] != "none":
                require(
                    next(t for t, _, new in steps if new > 0) == row["new_ms"],
                    "incoming request",
                )
        arrival = {}
        for kind in ("none", "short", "long"):
            sample = [r for r in rows if r["kind"] == kind]
            arrival[kind] = dict(
                existing=round(median(r["existing_ms"] for r in sample), 4),
                new=round(median(r["new_ms"] for r in sample), 4)
                if kind != "none"
                else None,
                single_step=sum(len(r["steps"]) == 1 for r in sample),
            )
        traces = [
            r for i in (1, 2) for r in lines(path / (name + str(i)) / "http.jsonl")
        ]
        gaps = [
            b - a
            for r in traces
            for q in r["rows"]
            for a, b in zip(q["times"], q["times"][1:])
        ]
        summary[name] = dict(
            arrival=arrival,
            gaps=len(gaps),
            over25=sum(t > 25 for t in gaps),
            over100=sum(t > 100 for t in gaps),
            mixed=sum(bool(a and b) for r in traces for _, a, b in r["steps"]),
        )
    capture = lines(path / "local-diag" / "capture.jsonl")
    grid = {(s, m, i) for s in BATCHES for m in ("graph", "eager") for i in range(11)}
    for r in capture:
        grid.remove((r["shape"], r["arm"], r["rep"]))
        require(
            r["correct"]
            and r["tokens"] == [first["oracle"][k][0] for k in BATCHES[r["shape"]]],
            "fixed prompt",
        )
        require(0 < r["submit_ms"] <= r["wall_ms"], "host timer")
    require(not grid, "missing prompt pair")
    summary["capture"] = {
        s: {
            m: round(
                median(
                    r["wall_ms"] for r in capture if r["shape"] == s and r["arm"] == m
                ),
                4,
            )
            for m in ("graph", "eager")
        }
        for s in BATCHES
    }
    return summary


def csv_text(stats):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "load",
            "worker",
            "requests",
            "output_tokens",
            "tokens_s",
            "p95_first_ms",
            "p50_gap_ms",
            "p95_gap_ms",
            "p95_finish_ms",
            "p95_queue_ms",
            "mixed_steps",
            "decode_graph_replays",
            "rate_pass_1",
            "rate_pass_2",
        ]
    )
    for load, case in stats["loads"].items():
        for name in ("local", "vllm"):
            r = case[name]
            w.writerow(
                [
                    load,
                    name,
                    r["requests"],
                    r["tokens"],
                    r["tps"],
                    r["ttft"]["p95"],
                    r["tpot"]["p50"],
                    r["tpot"]["p95"],
                    r["end"]["p95"],
                    r["queue"]["p95"],
                    r["mixed_steps"],
                    r["replays"],
                    *r["pass_tps"],
                ]
            )
    return f.getvalue()

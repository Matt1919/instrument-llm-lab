"""Rebuild comparisons from the observed HTTP events without installing torch."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

from online.check import lines, ranks, require, summarize
from streaming.cases import schedules
from .design import BATCHES, GRID, ROOT, SOURCES, TRACE, fixed, traces


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate(folder, name, run, first, *, validate_config=None, validate_block=None):
    meta = read(folder / "meta.json")
    env, cfg = meta["env"], meta["config"]
    require((meta["engine"], meta["run"]) == (name, run), "wrong metadata")
    require(env["trace"] == sha256(TRACE.read_bytes()).hexdigest(), "trace hash")
    require(
        env["sources"]
        == {k: sha256((ROOT / k).read_bytes()).hexdigest() for k in SOURCES},
        "code hash",
    )
    for k in ("weights", "tokenizer", "template"):
        require(env[k] == first["env"][k], k)
    require(cfg["pages"] == 512 and cfg["kv_bytes"] == 224 * 2**20, "KV budget")
    if validate_config is not None:
        validate_config(meta)
    elif name == "local":
        require(
            cfg["method"] == "graph-packed-split" and len(cfg["captures"]) == 12,
            "local",
        )
    else:
        require(
            cfg["mode"] == "FULL_DECODE_ONLY"
            and sorted(cfg["captures"]) == [1, 2, 3, 4],
            "mode",
        )
        require(cfg["budget"] == (8192 if name == "vllm" else 2048), "scheduler budget")
        params = cfg["args"]
        for k, v in dict(
            max_num_seqs=4,
            max_model_len=2048,
            block_size=16,
            enable_prefix_caching=False,
            dtype="float16",
            async_scheduling=False,
            enforce_eager=False,
        ).items():
            require(params[k] == v, k)
    cases = traces(first["jobs"], run)
    require(
        all(c in cases for c in schedules(first["jobs"])), "previous trace mismatch"
    )
    records = lines(folder / "http.jsonl")
    for row, expected in zip(records, cases, strict=True):
        require(
            (row["seed"], row["load"]) == (expected["seed"], expected["load"]), "order"
        )
        require([r["key"] for r in row["rows"]] == expected["keys"], "job ids")
        require(
            [r["offset"] for r in row["rows"]] == expected["offsets"], "arrival times"
        )
        require(0 < row["replays"] <= len(row["steps"]), "missing graph")
        require(not row["errors"], "HTTP errors or divergent outputs")
        emitted = sum(len(pre) + dec for _, pre, dec in row["steps"])
        require(
            emitted == sum(len(r["tokens"]) for r in row["rows"]), "stream event count"
        )
        require(
            sorted(x for _, pre, _ in row["steps"] for x in pre)
            == sorted(len(first["jobs"][k]["ids"]) for k in expected["keys"]),
            "prompt count",
        )
        require(
            all(isfinite(t) and t > 0 for t, _, _ in row["steps"]),
            "invalid step duration",
        )
        row["run"] = run
    batches = []
    for kind in ("fixed", "events"):
        items = lines(folder / (kind + ".jsonl"))
        schedule = [(k, i) for k, i in fixed(run) if kind == "fixed" or i < 3]
        require([(r["shape"], r["rep"]) for r in items] == schedule, "fixture matrix")
        for r in items:
            require(
                not r["errors"]
                and r["replays"] > 0
                and r["decode_ms"] > 0
                and r["first_ms"] > 0,
                "diagnostic error",
            )
            if validate_block is not None:
                validate_block(r)
            elif name != "limited":
                require(
                    r["initial"] == [1] * len(BATCHES[r["shape"]])
                    and r["steps"] == r["replays"] == 10,
                    "decode coverage",
                )
            if kind == "events":
                require(
                    len(r["event_ms"]) == r["replays"] and min(r["event_ms"]) > 0,
                    "CUDA events",
                )
            batches.append(r)
    return meta, records, batches


def rate(r):
    rows = r["rows"]
    duration = max(q["sent"] + q["times"][-1] for q in rows) - min(
        q["sent"] for q in rows
    )
    return 1000 * sum(len(q["tokens"]) for q in rows) / duration


def metrics(rows, first):
    m = summarize(rows, first["oracle"])
    require(not m["failures"] and not m["mismatch"], "token mismatch")
    steps = [s for r in rows for s in r["steps"]]
    rates = [rate(r) for r in rows]
    stalls = [q["times"][0] - q["queue"] for r in rows for q in r["rows"]]
    return dict(
        requests=m["requests"],
        tokens=m["gap_count"] + m["requests"],
        tps=round(median(rates), 3),
        ttft=m["first"],
        tpot=m["gap"],
        end=m["completion"],
        queue=m["queue"],
        first_minus_queue=ranks(stalls),
        send_lag=m["send_lag"],
        replays=sum(r["replays"] for r in rows),
        steps=len(steps),
        mixed_steps=sum(bool(p and n) for t, p, n in steps),
        prefill_steps=sum(bool(p) for t, p, n in steps),
        no_emit=sum(not p and not n for t, p, n in steps),
        mean_steps=round(len(steps) / len(rows), 2),
        median_prefill_step_ms=round(median(t for t, p, n in steps if p), 3),
        pass_tps=[
            round(median(rate(r) for r in rows if r["run"] == i), 3)
            for i in sorted({r["run"] for r in rows})
        ],
    )


def paired(left, right):
    def group(rs):
        return {
            s: median([rate(r) for r in rs if r["seed"] == s])
            for s in sorted({r["seed"] for r in rs})
        }

    a, b = group(left), group(right)
    require(a.keys() == b.keys(), "unpaired")
    ratios = [a[k] / b[k] for k in a]
    return dict(
        median_ratio=round(median(ratios), 4),
        wins=sum(v > 1 for v in ratios),
        per_seed={k: round(a[k] / b[k], 4) for k in a},
    )


def fixtures(rows, shape):
    items = [r for r in rows if r["shape"] == shape]
    normal = [r for r in items if "event_ms" not in r]
    tagged = [r for r in items if "event_ms" in r]

    def mid(fn):
        return round(median(fn(r) for r in normal), 4)

    return dict(
        n=len(normal),
        add_ms=mid(lambda r: r["add_ms"]),
        first_ms=mid(lambda r: r["first_ms"] + r["add_ms"]),
        steps=mid(lambda r: r["steps"]),
        decode_step_ms=mid(lambda r: r["decode_ms"] / r["steps"]),
        total_ms=mid(lambda r: r["add_ms"] + r["first_ms"] + r["decode_ms"]),
        graph_ms=round(median(sum(r["event_ms"]) / r["replays"] for r in tagged), 4),
    )


def analyse(path):
    first = lines(TRACE)[0]
    records = {k: [] for k in ("local", "vllm")}
    batches = {k: [] for k in records}
    passes = {}
    common = None
    for name, run in GRID:
        k = f"{name}{run}"
        meta, rows, blocks = validate(path / k, name, run, first)
        if common is None:
            common = meta["env"]
        require(common == meta["env"], "environment mismatch")
        passes[k] = {key: meta[key] for key in ("setup_s", "allocated", "peak_http")}
        batches[name].extend(blocks)
        records[name].extend(rows)
    results = dict(environment=common, passes=passes, loads={}, fixed={})
    for load in ("high", "burst"):
        runs = {k: [r for r in rr if r["load"] == load] for k, rr in records.items()}
        summary = {k: metrics(rr, first) for k, rr in runs.items()}
        summary["local_over_vllm"] = paired(runs["local"], runs["vllm"])
        results["loads"][load] = summary
    for shape in BATCHES:
        results["fixed"][shape] = {k: fixtures(rr, shape) for k, rr in batches.items()}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = analyse(args.path)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        (args.path / "summary.json").write_text(result, encoding="utf8", newline="\n")
    else:
        require(
            (args.path / "summary.json").read_text(encoding="utf8") == result,
            "stale summary",
        )
    for name, data in report["loads"].items():
        for k in ("local", "vllm"):
            r = data[k]
            print(
                name,
                k,
                r["requests"],
                r["tokens"],
                r["tps"],
                *[r[x]["p95"] for x in ("ttft", "tpot", "end", "queue")],
            )
        print("local/vLLM", data["local_over_vllm"])
    for name, data in report["fixed"].items():
        print(name, data)

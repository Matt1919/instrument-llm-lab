"""Strictly report measurements from the artifact tree, not the cloned source results."""

import ast
import collections
import json
import math
import statistics as st
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def pct(xs, q=0.95):
    return sorted(xs)[math.ceil(q * len(xs)) - 1]


def tracet(r):
    return (
        1000
        * sum(len(z["tokens"]) for z in r)
        / (max(z["sent"] + z["times"][-1] for z in r) - min(z["sent"] for z in r))
    )


def metrics(rows):
    return {
        k: round(v, 4)
        for k, v in dict(
            ttft95=pct([z["times"][0] for z in rows]),
            ttft50=st.median(z["times"][0] for z in rows),
            que95=pct([z["queue"] for z in rows]),
            gap95=pct([b - a for z in rows for a, b in zip(z["times"], z["times"][1:])]),
            end95=pct([z["times"][-1] for z in rows]),
            lagmax=max(z["sent"] - z["offset"] for z in rows),
        ).items()
    }


def save(p, x):
    Path(p).write_text(json.dumps(x, indent=1, ensure_ascii=False), encoding="utf8")


out = {}
sparse = ast.literal_eval(
    Path("test_triton_sparse.log").read_text(encoding="utf-8-sig").strip()
)
block = [
    ast.literal_eval(i)
    for i in Path("test_triton_block_gemm.log").read_text(encoding="utf-8-sig").splitlines()
]
disp = [
    ast.literal_eval(i)
    for i in Path("test_adaptive_dispatch.log").read_text(encoding="utf-8-sig").splitlines()
]
assert all(r["finite_match"] and r["top1_match"] for r in sparse + block) and all(
    r["top1"] and r["finite"] and r["mode"] == r["expected_mode"] for r in disp
)
out["tests"] = list(map(len, [sparse, block, disp]))
if Path("pair_stats.json").exists():
    out["pairs"] = read("pair_stats.json")
if Path("http-local.jsonl").exists():
    records = [json.loads(line) for line in Path("http-local.jsonl").read_text().splitlines()]
    print("http runs", len(records))
    assert not any(d["errors"] for d in records)
    result = {}
    for load in ["high", "burst"]:
        subset = [z for z in records if z["load"] == load]
        result[load] = {}
        for policy in ["whole", "c128", "skip128"]:
            cases = sorted(
                [z for z in subset if z["policy"] == policy], key=lambda z: z["seed"]
            )
            if not cases:
                continue
            rows = [r for c in cases for r in c["rows"]]
            per = [
                dict(seed=z["seed"], **metrics(z["rows"]), tps=round(tracet(z["rows"]), 3))
                for z in cases
            ]
            m = dict(
                n=len(rows),
                **metrics(rows),
                tps=round(st.median(z["tps"] for z in per), 4),
                skipped=sum(z["skip"] for z in cases),
            )
            print(load, policy, m)
            result[load][policy] = dict(**m, traces=per)
        if len(result[load]) == 3:
            for metric in ("gap95", "end95", "tps"):
                print(
                    load,
                    "count skip wins vs c128",
                    metric,
                    sum(
                        (a[metric] > b[metric]) if metric == "tps" else (a[metric] < b[metric])
                        for a, b in zip(
                            result[load]["skip128"]["traces"], result[load]["c128"]["traces"]
                        )
                    ),
                )
    out["http"] = result
if Path("lab-times.json").exists():
    ts = read("lab-times.json")
    times = {}
    for k in ["short1", "long1", "short4", "mixed4"]:
        g = [r for r in ts if r["work"] == k]
        times[k] = [
            g[0]["input_lengths"],
            round(st.median(r["prefill"] for r in g), 3),
            round(st.median(x for r in g for x in r["decode"]), 3),
            len(g),
        ]
    print("times", times)
    out["times"] = times
if Path("lab-profiler.json").exists():
    ps = read("lab-profiler.json")
    out["kernel_pct"] = {}
    for p in ps:
        u = p["attributed_us"]
        if u <= 0:
            continue
        t = {k: round(v * 100 / u, 2) for k, v in p["kernel_us"].items()}
        out["kernel_pct"][p["work"] + "-" + p["phase"]] = dict(
            **t, ms=round(u / p["steps"] / 1000, 4)
        )
        print(p["work"], p["phase"], round(u / p["steps"] / 1000, 3), t)
if Path("instrument-predictions.json").exists():
    pred = read("instrument-predictions.json")
    out["probe"] = {
        "n": len(pred),
        "valid": sum(r["valid"] for r in pred),
        "passed": sum(r["greedy"] == r["gold"] for r in pred),
        "steps": sum(len(r["equal"]) for r in pred),
        "top1diff": sum(r["top1"].count(False) for r in pred),
        "supportdiff": sum(r["equal"].count(False) for r in pred),
        "labels": dict(
            collections.Counter(r["gold"] + " to " + str(r["greedy"]) for r in pred)
        ),
        "choices": dict(
            collections.Counter(
                str(r["steps"][r["select_step"]][:2])
                if r["select_step"] is not None
                else "absent"
                for r in pred
            )
        ),
    }
    print(out["probe"])
if Path("mixed-head.json").exists():
    out["mixed"] = []
    for d in read("mixed-head.json"):
        n = d["free"]
        t = d["times"]
        ss = {
            "unconstrained": n,
            "time_ms": d["summary"],
            "checks": len(d["checks"]),
            "mismatched_batches": sum(not (a and b) for k, a, b in d["checks"]),
            "wall_ms": {
                m: round(st.median(x[m][1] for x in t), 4) for m in ["dense", "gsp", "split"]
            },
        }
        print(ss)
        out["mixed"].append(ss)
if Path("lab-times.json").exists():
    out["first_decode_ms"] = {
        k: round(st.median(r["decode"][0] for r in ts if r["work"] == k), 3) for k in times
    }
    print("first_decode_ms", out["first_decode_ms"])
if Path("padding.json").exists():
    pad = read("padding.json")
    out["grouping"] = {}
    for metric in ("prefill", "complete"):
        a, b = ([r[k][metric] for r in pad] for k in ["mixed", "grouped"])
        ratios = [y / x for x, y in zip(a, b)]
        out["grouping"][metric] = dict(
            n=len(a),
            mixed_ms=round(st.median(a), 3),
            grouped_ms=round(st.median(b), 3),
            paired_reduction_pct=round(100 * (1 - st.median(ratios)), 2),
            wins=sum(r < 1 for r in ratios),
            range_pct=[round(100 * (1 - r), 1) for r in (max(ratios), min(ratios))],
        )
    print("grouping", out["grouping"])
if Path("kv-attribution.json").exists():
    out["kv"] = {}
    kv = read("kv-attribution.json")
    for r in kv:
        u = r["kernel_us"]
        denom = sum(u.values())
        out["kv"].setdefault(r["work"], []).append(
            {k: round(100 * v / denom, 2) for k, v in u.items()}
        )
    print("kv", out["kv"])
q = Path("q35/results/qwen35-batch-kernel-compare/results.json")
if q.exists():
    out["q35_block"] = read(q)
save("summary.json", out)

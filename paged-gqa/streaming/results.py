"""CPU-only validation. Invoke as python -m streaming.results <result directory>."""

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from online.check import lines, ranks, require, summarize


def recorded(folder):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf8"))
    first = json.loads(
        (Path(__file__).resolve().parents[2] / "online" / "http.jsonl")
        .read_text(encoding="utf8")
        .splitlines()[0]
    )
    require(meta["weights"] == first["env"]["weights"], "wrong model weights")
    return meta, first


def check_validation(folder, meta, first):
    v = json.loads((folder / "validation.json").read_text(encoding="utf8"))
    require(set(v["paths"]) == set(meta["methods"]), "missing method")
    stats = {}
    for method, row in v["paths"].items():
        require(row["archive"] == first["oracle"], "archive")
        require(
            row["cancelled"] == 2 and row["free_pages"] == 512 and row["reused"] > 0,
            "lifecycle",
        )
        require(
            len(row["survivors"]) == 4
            and all(
                tokens == first["oracle"][k] for k, tokens in row["survivors"].items()
            ),
            "cancelled neighbour",
        )
        require(set(row["long"]) == set(v["native"]), "supplementary check")
        matched = sum(tokens == v["native"][k] for k, tokens in row["long"].items())
        stats[method] = dict(
            matched=matched,
            extended=len(row["long"]),
            differences=row["errors"],
            reused=row["reused"],
        )
    return stats


def validate_http(records, meta, first):
    expected = {
        (case["seed"], case["load"], m): case
        for case in meta["cases"]
        for m in meta["methods"]
    }
    groups = defaultdict(list)
    for row in records:
        key = row["seed"], row["load"], row["method"]
        case = expected.pop(key)
        require([r["key"] for r in row["rows"]] == case["keys"], "job order")
        require([r["offset"] for r in row["rows"]] == case["offsets"], "arrival order")
        require(0 <= row["replays"] <= row["calls"], "replay count")
        if key[2].startswith("graph-"):
            require(row["replays"] == row["calls"] > 0, "unexpected eager fallback")
        else:
            require(row["replays"] == 0, "unexpected graph")
        groups[key[1], key[2]].append(row)
    require(not expected, "incomplete HTTP runs")
    out = []
    for (load, m), group in sorted(groups.items()):
        summary = summarize(group, first["oracle"])
        long = [
            r
            for g in group
            for r in g["rows"]
            if r["key"].endswith("-manual") and "error" not in r
        ]
        out.append(
            dict(
                load=load,
                method=m,
                **summary,
                manual_first=ranks([r["times"][0] for r in long]),
                replays=sum(g["replays"] for g in group),
            )
        )
    return out


def paired(a, b):
    """Per-trace rate ratios. Five paired values are descriptive, not iid token samples."""
    av = {s["seed"]: s["tps"] for s in a["seeds"]}
    bv = {s["seed"]: s["tps"] for s in b["seeds"]}
    if av.keys() != bv.keys() or len(av) != a["requests"] // 6:
        return None
    ratios = [av[s] / bv[s] for s in sorted(av)]
    return dict(
        median=round(st.median(ratios), 4),
        wins=sum(x > 1 for x in ratios),
        ratios=[round(x, 4) for x in ratios],
    )


def block_times(records, methods):
    groups = defaultdict(list)
    seen = set()
    for r in records:
        key = r["case"], r["method"], r["rep"]
        require(
            key not in seen and 0 <= r["rep"] < 7 and r["steps"] == 10, "repetition"
        )
        seen.add(key)
        require(r["ms"] > 0 and len(r["keys"]) == 4, "timing")
        if r["method"].startswith("graph-"):
            require(r["calls"] == r["replays"] == r["steps"], "block fallback")
        groups[key[:2]].append(r["ms"] / r["steps"])
    require(
        set(groups) == {(n, m) for n in ("short", "mixed") for m in methods},
        "block coverage",
    )
    require(all(len(x) == 7 for x in groups.values()), "block count")
    return {
        n: {m: round(st.median(groups[n, m]), 4) for m in methods}
        for n in ("short", "mixed")
    }


def process(folder):
    meta, first = recorded(folder)
    checks = check_validation(folder, meta, first)
    rows = validate_http(lines(folder / "http.jsonl"), meta, first)
    comparisons = {}
    for r in rows:
        controls = [
            b for b in rows if b["load"] == r["load"] and b["method"] != r["method"]
        ]
        comparisons[r["load"] + "/" + r["method"]] = {
            b["method"]: paired(r, b) for b in controls
        }
    blocks = (
        block_times(lines(folder / "blocks.jsonl"), meta["methods"])
        if (folder / "blocks.jsonl").exists()
        else {}
    )
    return dict(validation=checks, http=rows, paired_tps=comparisons, block_ms=blocks)


def write(folder):
    stats = process(folder)
    (folder / "summary.json").write_text(
        json.dumps(stats, indent=1, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    with (folder / "http.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "load",
                "method",
                "requests",
                "failed",
                "mismatch",
                "tokens_s",
                "p95_ttft_ms",
                "p95_gap_ms",
                "p95_complete_ms",
                "p95_queue_ms",
                "p95_manual_ttft_ms",
                "graph_replays",
            ]
        )
        for r in stats["http"]:
            line = [
                r["load"],
                r["method"],
                r["requests"],
                len(r["failures"]),
                len(r["mismatch"]),
                r["tps"],
            ]
            line.extend(
                r[k]["p95"]
                for k in ("first", "gap", "completion", "queue", "manual_first")
            )
            w.writerow(line + [r["replays"]])
            print(*line)
    print(stats["block_ms"])
    require(
        not any(r["failures"] or r["mismatch"] for r in stats["http"]),
        "bad rows, see summary",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    write(parser.parse_args().folder)

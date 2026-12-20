"""Recompute the report on a CPU. Check the measured source, schedule and output IDs."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import random
from statistics import median

from mixed.analysis import admission
from online.check import lines, ranks, require
from versus.analysis import fixtures, metrics, paired, read, validate
from versus.design import BATCHES, TRACE
from .layout import BUDGET, CAPS

HERE = Path(__file__).resolve().parent
ENGINES = ("mixed", "vllm", "chunked")
GRID = [(k, 1) for k in ENGINES] + [(k, 2) for k in reversed(ENGINES)]


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def source_check(meta):
    expected = {"attention.py", "layout.py", "engine.py", "bench.py"}
    controls = {
        "versus/diagnose.py",
        "mixed/bench.py",
        "mixed/attention.py",
        "mixed/layout.py",
        "mixed/engine.py",
    }
    require(
        meta["sources"] == {k: digest(HERE / k) for k in expected}, "measured sources"
    )
    require(
        meta["controls"] == {k: digest(HERE.parent / k) for k in controls},
        "control sources",
    )
    previous = HERE.parent / "mixed/results"
    require(
        meta["env"] == read(previous / "summary.json")["environment"],
        "environment drift",
    )
    k = meta["engine"]
    baseline = k if k in ("mixed", "vllm") else "mixed"
    ref = read(previous / f"{baseline}{meta['run']}" / "meta.json")["config"]
    if k != baseline:
        ref.update(method=k, prompt_caps=list(CAPS), budget=BUDGET)
    require(meta["config"] == ref, "unexpected engine parameters")
    count = {"mixed": 21, "vllm": 0, "private": len(CAPS), "chunked": 1}[k]
    require(
        meta["graph_pools"] == count and meta["reserved"] >= meta["allocated"] > 0,
        "allocator",
    )


def check_block(r):
    # The three shorter streams have already advanced while the manual finishes.
    mixed = r["shape"] == "mixed4"
    expected = [1, 3, 3, 3] if mixed else [1] * len(BATCHES[r["shape"]])
    require(
        r["initial"] == expected and r["prefills"] == (3 if mixed else 1),
        "slice progress",
    )
    require(r["steps"] == r["replays"] == 10, "decode replay count")


def audit_counts(row):
    stats = row["admission"]
    lengths = sum(sum(pre) for _, pre, _ in row["steps"])
    require(stats["real"] - stats["decode_rows"] == lengths, "missing prompt token")
    require(stats.get("partial", 0) == stats.get("resumed", 0), "incomplete slice")
    require(
        stats["prompt"] + stats.get("decode", 0) == len(row["steps"]) == row["replays"],
        "replay count",
    )
    require(stats["padding"] >= 0 and stats["prompt"] > 0, "invalid input shape")


def audit_checks(checks, first):
    c = read(checks)
    require(c["weights"] == first["env"]["weights"], "verification model")
    require(
        c["sources"]
        == {
            k: digest(HERE / k)
            for k in ("attention.py", "engine.py", "layout.py", "verify.py")
        },
        "verification code",
    )
    paths = c["paths"]
    require(
        not paths["errors"] and paths["archive"] == first["oracle"], "reference IDs"
    )
    require(paths["long"] == c["native"] and len(paths["long"]) == 4, "long trajectory")
    for group in (paths["survivors"], c["http"]):
        require(
            len(group) >= 2 and all(first["oracle"][k] == v for k, v in group.items()),
            "survivor IDs",
        )
    require(
        paths["free_pages"] == 512
        and paths["reused"] > 0
        and paths["cancelled"] == 0
        and c["cancel_after"] == BUDGET - 1,
        "partial cancellation",
    )
    order = list(CAPS)
    random.Random(765).shuffle(order)
    require(
        c["visits"]["order"] == [*CAPS, *order, *reversed(CAPS)]
        and set(map(int, c["visits"]["expected"])) == set(CAPS),
        "bucket visits",
    )
    worst = max(item["max_abs"] for item in c["kernels"])
    require(len(c["kernels"]) == 7 and worst < 0.003, "fragmented KV")
    return dict(
        max_abs=worst,
        visits=len(c["visits"]["order"]),
        cancel_after=c["cancel_after"],
        reused=paths["reused"],
    )


def arrivals(path, engine, i):
    rows = lines(path / "arrivals.jsonl")
    rng = random.Random(349 + i)
    order = [
        (r, k)
        for r in range(-1, 12)
        for k in rng.sample(["none", "short", "long"], 3)
        if r >= 0
    ]
    require([(r["rep"], r["kind"]) for r in rows] == order, "arrival grid")
    for r in rows:
        # The counter ends once the incoming and three resident outputs arrive.
        # vLLM captures pure decode only. The old prompt graph ends at 1,088.
        expected = {
            "none": 1,
            "short": int(engine != "vllm"),
            "long": 2 if engine == "chunked" else 0,
        }
        require(
            r["correct"] and r["replays"] == expected[r["kind"]],
            "arrival output or replay",
        )
        steps = r["steps"]
        old = next(t for t, v, _ in steps if min(v) > 0)
        new = next((t for t, _, n in steps if n), None)
        require(
            (old, new) == (r["existing_ms"], r["new_ms"])
            and (new is None) == (r["kind"] == "none"),
            "arrival times",
        )
    return rows


def probe_summary(rows):
    out = {}
    for kind in ("none", "short", "long"):
        trials = [r for r in rows if r["kind"] == kind]
        out[kind] = {"n": len(trials)}
        for col in ("existing_ms", "new_ms"):
            if trials[0][col] is None:
                continue
            nums = [r[col] for r in trials]
            out[kind][col] = round(median(nums), 3)
            out[kind][col + "_p95"] = ranks(nums)["p95"]
    return out


def client(rows, first):
    data = metrics(rows, first)
    manual = [q for r in rows for q in r["rows"] if q["key"].endswith("-manual")]
    require(len(manual) == len(rows) == 20, "manual sample count")
    data.update(
        manual_n=len(manual),
        manual_pass_medians=[
            round(
                median(
                    q["times"][0]
                    for r in rows
                    if r["run"] == i
                    for q in r["rows"]
                    if q["key"].endswith("-manual")
                ),
                3,
            )
            for i in (1, 2)
        ],
        manual_ttft=ranks([r["times"][0] for r in manual]),
        manual_queue=ranks([r["queue"] for r in manual]),
        manual_end=ranks([r["times"][-1] for r in manual]),
        manual_after_queue=ranks([r["times"][0] - r["queue"] for r in manual]),
        slow_steps=sum(t > 90 for r in rows for t, _, _ in r["steps"]),
    )
    return data


def collect(path, engine, i, first):
    sub = path / f"{engine}{i}"
    meta, rows, blocks = validate(
        sub,
        engine,
        i,
        first,
        validate_config=source_check,
        validate_block=check_block if engine == "chunked" else None,
    )
    require(
        meta["peak_reserved"] >= meta["reserved_http"] >= meta["reserved"]
        and meta["peak_allocated"] >= meta["peak_http"] >= meta["allocated"],
        "peak counters",
    )
    if engine in ("mixed", "chunked"):
        for row in rows:
            if engine == "chunked":
                audit_counts(row)
            else:
                admission(row)
    return meta, rows, blocks, arrivals(sub, engine, i)


def sensitivity(path, environment, first):
    data = read(path)
    require(
        data["env"] == environment and data["code"] == digest(HERE / "paired.py"),
        "paired setup",
    )
    require(
        data["probe"] == {k: first["oracle"][k] for k in ("R07", "T01")}, "HTTP probe"
    )
    rows = data["trials"]
    require([r["rep"] for r in rows] == list(range(20)), "missing paired repetition")
    require(
        sum(next(iter(r["single"])) == "mixed" for r in rows) == 10, "unbalanced order"
    )
    for r in rows:
        require(
            set(r["single"]) == {"mixed", "chunked"}
            and set(r["inject"]) == {"mixed", "whole", "chunked"},
            "missing arm",
        )
        for s in r["single"].values():
            require(
                not s["errors"]
                and s["shape"] == "long1"
                and s["steps"] == s["replays"] == 10
                and s["prefills"] == 1,
                "solo replay",
            )
        for k, v in r["inject"].items():
            require(
                v["correct"]
                and v["replays"] == {"mixed": 0, "chunked": 2, "whole": 1}[k],
                "injection graph",
            )
            require(
                v["existing_ms"] == v["steps"][0][0]
                and v["new_ms"] == v["steps"][-1][0],
                "clock",
            )

    def contrast(label, series):
        stats = {k: round(median(v), 3) for k, v in series.items()}
        for k in set(series).intersection({"mixed", "whole"}):
            deltas = [u - v for u, v in zip(series["chunked"], series[k], strict=True)]
            stats["delta_vs_" + k] = round(median(deltas), 3)
            stats["faster_than_" + k] = sum(x < 0 for x in deltas)
        return label, dict(sorted(stats.items()))

    return dict(
        [
            contrast(
                "single",
                {
                    k: [
                        r["single"][k]["first_ms"] + r["single"][k]["add_ms"]
                        for r in rows
                    ]
                    for k in ("mixed", "chunked")
                },
            ),
            *[
                contrast(
                    metric,
                    {
                        k: [r["inject"][k][metric] for r in rows]
                        for k in ("mixed", "whole", "chunked")
                    },
                )
                for metric in ("existing_ms", "new_ms")
            ],
        ]
    )


def analyse(path):
    first = lines(TRACE)[0]
    private = read(path / "private1/meta.json")
    require((private["engine"], private["run"]) == ("private", 1), "private worker")
    source_check(private)
    report = dict(
        environment=private["env"],
        checks=audit_checks(path / "checks.json", first),
        sensitivity=sensitivity(path / "paired.json", private["env"], first),
        private=private["reserved"],
        passes={},
        memory={},
        loads={},
        fixed={},
        probes={},
    )
    records, fixtures_, injections = ({k: [] for k in ENGINES} for _ in range(3))
    fields = (
        "allocated",
        "reserved",
        "peak_http",
        "reserved_http",
        "peak_allocated",
        "peak_reserved",
        "graph_pools",
    )
    for name, i in GRID:
        meta, rows, blocks, probes = collect(path, name, i, first)
        report["passes"][f"{name}{i}"] = {k: meta[k] for k in (*fields, "setup_s")}
        records[name].extend(rows)
        fixtures_[name].extend(blocks)
        injections[name].extend(probes)
        report["passes"][f"{name}{i}"]["long_ms"] = probe_summary(probes)["long"]
        report["passes"][f"{name}{i}"]["solo_ms"] = fixtures(blocks, "long1")[
            "first_ms"
        ]
    for name in ENGINES:
        report["memory"][name] = {
            k: max(report["passes"][f"{name}{n}"][k] for n in (1, 2)) for k in fields
        }
        report["probes"][name] = probe_summary(injections[name])
    for shape in BATCHES:
        report["fixed"][shape] = {k: fixtures(v, shape) for k, v in fixtures_.items()}
    for load in ("high", "burst"):
        groups = {k: [r for r in v if r["load"] == load] for k, v in records.items()}
        result = {k: client(rows, first) for k, rows in groups.items()}
        for name in ("mixed", "vllm"):
            left, right = groups["chunked"], groups[name]
            result["over_" + name] = paired(left, right)
            result["over_" + name]["passes"] = [
                paired(
                    [r for r in left if r["run"] == i],
                    [r for r in right if r["run"] == i],
                )["median_ratio"]
                for i in (1, 2)
            ]
        counts = Counter()
        for r in groups["chunked"]:
            counts.update(r["admission"])
        result["chunks"] = dict(counts)
        report["loads"][load] = result
    return report

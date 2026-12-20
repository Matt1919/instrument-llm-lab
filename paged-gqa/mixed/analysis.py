"""Audit the six workers and the controlled arrival study with the standard library."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

from online.check import lines, require
from versus.analysis import fixtures, metrics, paired, read, validate
from versus.design import BATCHES, TRACE

from .layout import CAPS, capacity

HERE = Path(__file__).resolve().parent
ENGINES = ("local", "vllm", "mixed")
GRID = [(k, 1) for k in ENGINES] + [(k, 2) for k in reversed(ENGINES)]
MODES = {
    "eager": (False, False),
    "mix_only": (True, False),
    "graphs_only": (False, True),
    "both": (True, True),
}


def digest(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def hashes(script):
    return {s: digest(s) for s in ("attention.py", "engine.py", "layout.py", script)}


def candidate(meta):
    cfg = meta["config"]
    require(
        cfg["method"] == "mixed"
        and cfg["prompt_caps"] == list(CAPS)
        and len(cfg["captures"]) == 12,
        "graph coverage",
    )
    require(meta["mixed_sources"] == hashes("bench.py"), "candidate hash")


def admission(row):
    expected = Counter()
    for _, fresh, old in row["steps"]:
        if not fresh:
            expected["decode"] += 1
            continue
        n = sum(fresh) + old
        cap = capacity(n)
        expected.update(
            prompt=1,
            mixed=int(old > 0),
            real=n,
            padding=cap - n,
            replay=int(cap in CAPS),
        )
    require(expected == Counter(row["admission"]), "inconsistent admission counts")
    require(expected["replay"] + expected["decode"] == row["replays"], "graph count")
    return expected


def verification(path, first):
    check = read(path / "checks.json")
    require(
        check["sources"] == hashes("verify.py")
        and check["weights"] == first["env"]["weights"],
        "verification hashes",
    )
    paths = check["paths"]
    require(not paths["errors"] and paths["archive"] == first["oracle"], "archive")
    require(paths["long"] == check["native"] and len(paths["long"]) == 4, "long")
    require(
        paths["cancelled"] == 2 and paths["free_pages"] == 512 and paths["reused"] > 0,
        "cache",
    )
    require(len(check["http"]) == 2 and len(check["reorders"]) == 6, "probe coverage")
    for group in (check["http"], paths["survivors"]):
        require(
            all(v == first["oracle"][k] for k, v in group.items()), "replayed stream"
        )
    require([r["replays"] for r in check["boundary"]] == [1, 1, 1, 0], "boundary")
    err = max(r["max_abs"] for r in check["kernels"])
    require(len(check["kernels"]) == 7 and err < 0.003, "attention accuracy")
    data = read(path / "modes.json")
    kinds = ["none", "short", "long"]
    actual = [(r["kind"], r["mixed"], r["graphs"], r["rep"]) for r in data]
    require(
        sorted(actual)
        == sorted(product(kinds, (False, True), (False, True), range(12))),
        "ablation matrix",
    )
    require(all(r["correct"] and r["existing_ms"] > 0 for r in data), "arrival checks")
    times = {}
    for kind in kinds:
        times[kind] = {}
        for label, mode in MODES.items():
            trials = [
                r
                for r in data
                if r["kind"] == kind and (r["mixed"], r["graphs"]) == mode
            ]
            times[kind][label] = round(median(r["existing_ms"] for r in trials), 4)
    return dict(
        archive=len(paths["archive"]),
        long=len(paths["long"]),
        max_abs=err,
        reused=paths["reused"],
        trials=len(data),
        existing_ms=times,
    )


def step_breakdown(records):
    """Describe timing by observed prompt mix, without attributing launch costs."""
    groups = {k: [] for k in ("decode", "short", "manual")}
    for row in records:
        for time, fresh, _ in row["steps"]:
            category = (
                "decode"
                if not fresh
                else ("manual" if max(fresh) > CAPS[-1] else "short")
            )
            groups[category].append(time)
    return {
        k: dict(
            n=len(v), median_ms=round(median(v), 4), over_90_ms=sum(t > 90 for t in v)
        )
        for k, v in groups.items()
    }


def analyse(path):
    first = lines(TRACE)[0]
    previous = read(HERE.parent / "versus/results/summary.json")["environment"]
    records = {k: [] for k in ENGINES}
    blocks = {k: [] for k in ENGINES}
    passes = {}
    for engine, i in GRID:
        name = f"{engine}{i}"
        sub = path / name
        meta, rows, fixtures_ = validate(
            sub,
            engine,
            i,
            first,
            validate_config=candidate if engine == "mixed" else None,
        )
        require(meta["env"] == previous, "environment changed")
        ref = ("local" if engine == "mixed" else engine) + str(i)
        control = read(HERE.parent / "versus/results" / ref / "meta.json")["config"]
        if engine == "mixed":
            require(meta["config"]["captures"] == control["captures"], "decode graphs")
        else:
            require(meta["config"] == control, "control configuration changed")
        mem = read(sub / "memory.json")
        require(
            mem["launcher"] == digest("run.py")
            and mem["peak_reserved"] >= meta["peak_http"] >= meta["allocated"] > 0,
            "memory or launcher",
        )
        passes[name] = {k: meta[k] for k in ("setup_s", "allocated", "peak_http")}
        passes[name]["peak_reserved"] = mem["peak_reserved"]
        blocks[engine].extend(fixtures_)
        records[engine].extend(rows)
    prior = []
    for i in (1, 2):
        directory = HERE.parent / "versus/results" / f"vllm{i}"
        meta, rows, _ = validate(directory, "vllm", i, first)
        require(meta["env"] == previous, "archived environment")
        prior.extend(rows)
    summary = dict(
        environment=previous,
        passes=passes,
        verification=verification(path / "verify", first),
        steps={k: step_breakdown(rows) for k, rows in records.items()},
        loads={},
        fixed={},
    )
    for load in ("high", "burst"):
        selection = {
            k: [r for r in rows if r["load"] == load] for k, rows in records.items()
        }
        group = {k: metrics(rows, first) for k, rows in selection.items()}
        counts = Counter()
        for row in selection["mixed"]:
            counts.update(admission(row))
        group["admission"] = dict(counts)
        archived = [r for r in prior if r["load"] == load]
        group["archive_check"] = dict(
            previous_vllm_tps=metrics(archived, first)["tps"],
            mixed_over_previous=paired(selection["mixed"], archived),
        )
        for ref in ("local", "vllm"):
            left, right = selection["mixed"], selection[ref]
            outcome = paired(left, right)
            outcome["passes"] = [
                paired(
                    [r for r in left if r["run"] == i],
                    [r for r in right if r["run"] == i],
                )["median_ratio"]
                for i in (1, 2)
            ]
            group["mixed_over_" + ref] = outcome
        summary["loads"][load] = group
    for shape in BATCHES:
        summary["fixed"][shape] = {
            k: fixtures(rows, shape) for k, rows in blocks.items()
        }
    return summary

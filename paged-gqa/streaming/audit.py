"""Verify the recorded experiments on a CPU. See README for invocation."""

import json
import math
import random
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
from shutil import copyfile

from online.check import lines, require, valid

from .cases import BATCHES, METHODS, schedules
from .results import recorded, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "results"
DECODE = (
    "original",
    "folded",
    "single",
    "split",
    "graph-folded",
    "graph-single",
    "graph-split",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_inputs(folder, meta, first):
    for name, digest in meta["files"].items():
        file = (ROOT / name).resolve()
        require(
            file.is_relative_to(ROOT)
            and sha256(file.read_bytes()).hexdigest() == digest,
            name,
        )
    if folder.name == "decode":
        expected = [
            dict(
                seed=r["seed"],
                load=r["load"],
                keys=[j["key"] for j in r["rows"]],
                offsets=[j["offset"] for j in r["rows"]],
            )
            for r in lines(ROOT / "online/http.jsonl")[1:]
            if r["policy"] == "whole" and r["load"] in ("high", "burst")
        ]
        order = DECODE
    else:
        expected = list(schedules(first["jobs"]))
        order = METHODS
    require(meta["cases"] == expected and tuple(meta["methods"]) == order, "design")
    rng = random.Random(90210)
    plan = [
        (c["seed"], c["load"], m)
        for c in expected
        for m in rng.sample(order, len(order))
    ]
    records = lines(folder / "http.jsonl")
    require(
        [(r["seed"], r["load"], r["method"]) for r in records] == plan, "method order"
    )
    for row in records:
        for r in row["rows"]:
            require(
                r["diff"] is None
                and r["tokens"] == first["oracle"][r["key"]]
                and "error" not in r,
                "tokens",
            )
        if folder.name == "prefill":
            lengths = [len(first["jobs"][r["key"]]["ids"]) for r in row["rows"]]
            require(all(1 <= len(x) <= 4 for x in row["prompts"]), "prefill width")
            require(
                sorted(lengths) == sorted(k for x in row["prompts"] for k in x),
                "prefill membership",
            )
    return sum(len(row["rows"]) for row in records), sum(
        len(r["tokens"]) for row in records for r in row["rows"]
    )


def trajectories(folder, first):
    v = read(folder / "validation.json")
    native = v["native"]
    require(set(native) == {"T05", "R07", "R06", "T10"}, "length coverage")
    for k, seq in native.items():
        require(
            seq[:12] == first["oracle"][k] and 16 < len(seq) <= 40 and valid(seq), k
        )
        require(
            (len(seq) == 40 or seq[-1] in first["eos"])
            and not set(seq[:-1]).intersection(first["eos"]),
            "stopping",
        )
    for row in v["paths"].values():
        require(row["long"] == native and not row["errors"], "extended trajectory")
        require(
            set(row["survivors"]) == {"R07", "T08", "T10", "R09-manual"}, "survivors"
        )
    return native


def prefill_times(path):
    values = {}
    for item in lines(path):
        key = item["case"], item["method"], item["rep"]
        require(item["keys"] == BATCHES[key[0]] and key not in values, "prefill input")
        require(0 < item["ms"] and math.isfinite(item["ms"]), "prefill time")
        values[key] = item["ms"]
    require(len(values) == 2 * len(METHODS) * 7, "prefill count")
    return {
        k: {m: median(values[k, m, r] for r in range(7)) for m in METHODS}
        for k in BATCHES
    }


def regenerate(folder):
    # Regenerate on a temporary copy, leaving the original measurements untouched.
    with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        dest = Path(tmp)
        for f in ("meta.json", "validation.json", "http.jsonl", "blocks.jsonl"):
            if (folder / f).exists():
                copyfile(folder / f, dest / f)
        write(dest)
        for f in ("summary.json", "http.csv"):
            require((dest / f).read_bytes() == (folder / f).read_bytes(), f)


def verify_boundary(first):
    artifact = read(DATA / "boundaries.json")
    require(
        artifact["method"] == "graph-packed-split"
        and artifact["weights"] == first["env"]["weights"],
        "boundary configuration",
    )
    require(
        artifact["health"] == {k: first["oracle"][k] for k in ("R07", "T01")},
        "loopback",
    )
    require([r["replays"] for r in artifact["boundary"]] == [1, 1, 1, 0], "fallback")
    for n, row in zip((511, 1023, 1791, 2046), artifact["boundary"], strict=True):
        require(
            list(row["tokens"]) == row["order"] and len(row["order"]) == 4,
            "boundary batch",
        )
        seq = row["tokens"][str(n)]
        require(len(seq) == 3 and valid(seq), "boundary output")
        for k in ("T05", "T10", "R06"):
            require(row["tokens"][k] == first["oracle"][k][:3], "neighbour")


def check():
    requests = tokens = 0
    reference = None
    for name in ("decode", "prefill"):
        folder = DATA / name
        meta, first = recorded(folder)
        n, t = verify_inputs(folder, meta, first)
        requests += n
        tokens += t
        result = trajectories(folder, first)
        if reference is not None:
            require(reference == result, "native reference changed")
        reference = result
        regenerate(folder)
        print(name, n, "HTTP requests,", t, "output tokens")
    for row in lines(DATA / "decode/blocks.jsonl"):
        keys = (
            BATCHES["short"]
            if row["case"] == "short"
            else ["R08-manual", "T05", "R06", "T10"]
        )
        require(row["keys"] == keys, "decode input")
    timing = prefill_times(DATA / "prefill/prefill.jsonl")
    verify_boundary(first)
    print("First step (ms)", timing)
    print(requests, "exact HTTP responses,", tokens, "output tokens")


if __name__ == "__main__":
    check()

"""Recompute the prefix study using only Python's standard library."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import random
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = [0, 256, 848, 1280, 1692]
SHORT = [0, 1, 64, 128, 192, 256]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids(path, split):
    items = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    return [r["id"] for r in items if r["split"] == split]


def valid(ms):
    return isfinite(ms) and ms > 0


def token(t):
    return type(t) is int and 0 <= t < 151936


def check_pilot(path, original, dataset):
    raw = load(path)
    p, rows = raw["summary"], raw["results"]
    require(p["cases_sha256"] == digest(dataset), "Pilot data changed")
    require((p["prefix_tokens"], p["rounds"], p["questions"], p["pairs"]) ==
            (1692, 5, 24, 120), "Unexpected pilot design")
    require(sorted((r["id"], r["round"]) for r in rows) ==
            sorted((i, j) for i in original for j in range(1, 6)), "Pilot pairs missing")
    for k in ["full", "warm"]:
        require(all(valid(r[k]["ms"]) and token(r[k]["token"]) for r in rows), "Bad pilot trial")
        require(median(r[k]["ms"] for r in rows) == p[k + "_median_ms"], "Pilot median")
    require(sum(r["full"]["token"] == r["warm"]["token"] for r in rows) ==
            p["matching_first_tokens"], "Pilot token comparison")
    rate = 100 * (1 - p["warm_median_ms"] / p["full_median_ms"])
    require(abs(rate - p["reduction_pct"]) < 1e-6, "Pilot reduction")
    return {k: round(p[k], 3) for k in ("full_median_ms", "warm_median_ms", "reduction_pct",
                                       "matching_first_tokens", "pairs", "prefix_tokens")}


def paired(deltas):
    # One estimate per question before bootstrapping. The order is fixed by question ID.
    values = [median(deltas[k]) for k in sorted(deltas)]
    rng = random.Random(42)
    samples = sorted(median(rng.choices(values, k=len(values))) for _ in range(10000))
    return [round(x, 2) for x in (median(values), samples[249], samples[9749])]


def summarize(data):
    cases, extra = ROOT / "data/cases.jsonl", ROOT / "experiments/data/fresh.jsonl"
    original, follow = ids(cases, "test"), ids(extra, "fresh")
    require(len(set(original)) == 24 and len(set(follow)) == 8, "Question count")
    env, rows, audit = data["env"], data["rows"], data["audit"]
    exploratory = "driver" in env
    lengths_tested = SHORT if exploratory else MAIN
    if exploratory:
        require(env["driver"] == digest(HERE / "short.py"), "Wrong follow-up script")
    require(env["attention"] == "sdpa" and env["dtype"] == "FP16", "Wrong configuration")
    require(set(data["setup"]) == set(map(str, lengths_tested[1:])), "Unexpected setup arms")
    for name, path in [("cases", cases), ("followups", extra), ("runner", HERE / "bench.py")]:
        require(env[name] == digest(path), f"Hash mismatch for {name}")
    expected = load(ROOT / "experiments/runs/retest/env.json")
    require(env["weights"] == expected["weights"]["target"], "Wrong model")
    require(env["seed"] == (1337 if exploratory else 42) and env["batch"] == 1 and env["kv_bytes_per_token"] == 28672,
            "Unexpected design")
    randomizer = random.Random(env["seed"])
    for _ in range(5):
        randomizer.sample(lengths_tested[1:], len(lengths_tested)-1)
    require(len(rows) == 72, "Missing timings")
    lengths = {}
    for rnd in range(1, 4):
        for j, key in enumerate(randomizer.sample(original, len(original))):
            row = rows[(rnd-1)*24+j]
            require((row["id"], row["round"]) == (key, rnd), "Question order or pairing")
            require(lengths.setdefault(key, row["length"]) == row["length"] > max(lengths_tested),
                    "Changed prompt length")
            require([t["prefix"] for t in row["arms"]] == randomizer.sample(lengths_tested, len(lengths_tested)),
                    "Missing arm or changed timing order")
            require(all(valid(t["ms"]) and token(t["token"]) for t in row["arms"]), "Invalid trial")
    require([q["id"] for q in audit] == follow, "Follow-up set")
    for q in audit:
        require(set(q["outputs"]) == set(map(str, lengths_tested)), "Missing follow-up arm")
        for seq in q["outputs"].values():
            require(0 < len(seq) <= 16 and all(token(t) for t in seq)
                    and not set(seq[:-1]).intersection(env["eos"])
                    and (len(seq) == 16 or seq[-1] in env["eos"]), "Invalid token sequence")
    result = dict(pilot=check_pilot(HERE / "pilot.json", original, cases),
                  input_tokens=[min(lengths.values()), max(lengths.values())],
                  pairs_per_arm=len(rows), followups=len(follow), arms=[])
    for n in lengths_tested:
        deltas = defaultdict(list)
        times = defaultdict(list)
        differences = []
        for row in rows:
            arms = {a["prefix"]: a for a in row["arms"]}
            deltas[row["id"]].append(arms[0]["ms"] - arms[n]["ms"])
            times[row["round"]].append(arms[n]["ms"])
            if arms[0]["token"] != arms[n]["token"]:
                differences.append([row["id"], row["round"]])
        values = sum(times.values(), [])
        diff = [q["id"] for q in audit if q["outputs"]["0"] != q["outputs"][str(n)]]
        setup = data["setup"][str(n)] if n else []
        require(not n or (len(setup) == 5 and all(map(valid, setup))), "Invalid setup timings")
        saved, low, high = paired(deltas) if n else (0, 0, 0)
        setup_ms = median(setup) if n else 0
        result["arms"].append(dict(prefix=n, median_ms=round(median(values), 2),
            rounds_ms=[round(median(time), 2) for time in times.values()],
            saved_ms=saved, ci95=[low, high], setup_ms=round(setup_ms, 2),
            kv_mib=round(n * env["kv_bytes_per_token"] / 2**20, 2),
            break_even_hits=ceil(setup_ms/saved) if saved > 0 else None,
            first_token_differences=differences, sequence_differences=diff))
    return result


def control(data):
    base = load(HERE / "sweep.json")
    for field in ("cases", "weights", "gpu", "torch", "transformers"):
        require(data[field] == base["env"][field], f"Control mismatch for {field}")
    sizes = dict(full=0, explicit=0, one=1, partial=256, long=1692)
    require(data["runner"] == digest(HERE / "control.py") and data["seed"] == 2026
            and data["sizes"] == sizes, "Wrong control design")
    rng = random.Random(data["seed"])
    questions = ids(ROOT / "data/cases.jsonl", "test")
    lengths = {row["id"]: row["length"] for row in base["rows"]}
    rows = data["rows"]
    require(len(rows) == 72, "Missing controls")
    values = []
    for rnd in range(1, 4):
        for key in rng.sample(questions, len(questions)):
            row = rows[len(values)]
            require((row["id"], row["round"], row["length"]) == (key, rnd, lengths[key]),
                    "Unexpected control question")
            require([t["name"] for t in row["arms"]] == rng.sample(list(sizes), 5),
                    "Unexpected control order")
            for t in row["arms"]:
                require(t["skipped_mask"] is (t["name"] == "full")
                        and valid(t["ms"]) and token(t["token"]), "Invalid mask control")
            values.append((key, {t["name"]: t for t in row["arms"]}))
    result = {}
    for name in sizes:
        deltas = defaultdict(list)
        for key, v in values:
            deltas[key].append(v["explicit"]["ms"] - v[name]["ms"])
        saved, low, high = paired(deltas)
        result[name] = dict(median_ms=round(median(v[name]["ms"] for _, v in values), 2),
                            vs_explicit_ms=saved, ci95=[low, high],
                            first_token_differences=sum(v["explicit"]["token"] != v[name]["token"]
                                                        for _, v in values))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="Print the analysis for a new local run")
    cli.add_argument("--write", action="store_true", help="Regenerate the archived demo data")
    args = cli.parse_args()
    if args.write and args.input:
        cli.error("Keep new runs separate from the published archive")
    raw = load(args.input or HERE / "sweep.json")
    summary = control(raw) if args.input and "sizes" in raw else summarize(raw)
    if not args.input:
        followup = load(HERE / "short.json")
        primary = load(HERE / "sweep.json")
        for key in ("prompt_sha256", "weights", "tokenizer", "template", "gpu", "torch",
                    "transformers", "model", "python", "eos"):
            require(primary["env"][key] == followup["env"][key], f"Different {key}")
        require("driver" not in primary["env"] and "driver" in followup["env"], "Wrong run")
        summary["short"] = summarize(followup)["arms"]
        summary["control"] = control(load(HERE / "control.json"))
    public = ROOT / "results/prefix.json"
    if args.write:
        public.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n")
    if not args.input:
        require(summary == load(public), "Demo data differs from recomputed results")
    print(json.dumps(summary, indent=2))

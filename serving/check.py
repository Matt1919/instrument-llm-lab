"""Validate archived traces and recompute all browser statistics with the standard library."""
import argparse
from collections import Counter
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import random
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
POLICIES = dict(serial=[1, 512, False], waves=[4, 512, False],
                continuous=[4, 512, True], paged=[4, 16, True])
ARMS = ["implicit_native", "implicit_expanded", "explicit_native", "explicit_expanded"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify_env(env, seed, scripts):
    source = read(ROOT/"prefix/sweep.json")["env"]
    require(env["seed"] == seed and env["dtype"] == "FP16", "Configuration")
    for name in ("model", "weights", "tokenizer", "template", "transformers"):
        require(env[name] == source[name], "Wrong " + name)
    files = {"tasks.py", "serving/common.py", "data/cases.jsonl", "experiments/data/fresh.jsonl"}
    require(set(env["hashes"]) == files.union("serving/"+s for s in scripts), "Missing hash")
    for name, sha in env["hashes"].items():
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha, name)


def cases(extra=False):
    path = ROOT/("experiments/data/fresh.jsonl" if extra else "data/cases.jsonl")
    items = map(json.loads, path.read_text(encoding="utf8").splitlines())
    return [q["id"] for q in items if extra or q["split"] == "test"]


def valid_token(t):
    return type(t) is int and 0 <= t < 151936


def dispatch(data):
    verify_env(data["env"], 73, ["dispatch.py"])
    rng = random.Random(73)
    rows = data["rows"]
    lengths = {x["id"]: x["length"] for x in read(ROOT/"prefix/sweep.json")["rows"]}
    require(len(rows) == 24 and [t["arm"] for t in data["traces"]] == ARMS, "Profile design")
    for rnd in range(3):
        for j, key in enumerate(rng.sample(cases()[:8], 8)):
            r = rows[rnd*8+j]
            require((r["round"], r["id"], r["length"]) == (rnd, key, lengths[key]), "Input")
            require([x["arm"] for x in r["trials"]] == rng.sample(ARMS, 4), "Arm order")
            require(all(isfinite(x["ms"]) and x["ms"] > 0 and valid_token(x["token"])
                        for x in r["trials"]), "Invalid timing")
    result = {}
    for trace in data["traces"]:
        arm = trace["arm"]
        implicit, native = arm.startswith("implicit"), arm.endswith("_native")
        require(trace["sdpa_args"] == [12, 2 if native else 12, not implicit, implicit, native]
                and trace["layers"] == 28 and trace["ops"]["aten::scaled_dot_product_attention"] == 28,
                "Attention call mismatch")
        ops = [k.removeprefix("aten::_scaled_dot_product_") for k, v in trace["ops"].items()
               if k.startswith("aten::_scaled_dot_product_") and v == 28]
        require(len(ops) == 1, "Inspect mixed or unknown SDPA paths")
        trials = [{x["arm"]: x for x in r["trials"]} for r in rows]
        result[arm] = dict(median_ms=round(median(t[arm]["ms"] for t in trials), 2),
                           operator=ops[0], kernel_names=len(trace["kernels"]),
                           differences=sum(t[arm]["token"] != t[ARMS[0]]["token"] for t in trials))
    return result


def replay(run, requests, oracle, eos):
    # Reconstruct scheduling and logical allocation independently from recorded model calls.
    width, size, continuous = POLICIES[run["policy"]]
    keys = [q["key"] for q in requests]
    jobs = {q["key"]: q for q in requests}
    tokens = run["tokens"]
    require(set(tokens) == set(keys), "Missing output")
    for key, seq in tokens.items():
        require(0 < len(seq) <= jobs[key]["limit"] and all(map(valid_token, seq))
                and not set(seq[:-1]).intersection(eos)
                and (len(seq) == jobs[key]["limit"] or seq[-1] in eos), "Stopping")
    waiting, active, first, end = keys.copy(), {}, {}, {}
    counts = Counter()
    peak = waste = allocations = 0
    previous = 0
    for prefill, batch, ms in run["steps"]:
        require(isfinite(ms) and previous < ms <= run["ms"], "Invalid step time")
        previous = ms
        take = min(width-len(active), len(waiting)) if continuous or not active else 0
        expected = waiting[:take] if take else list(active)
        require(batch and batch == expected and prefill == int(take > 0), "Illegal admission")
        del waiting[:take]
        for key in batch:
            old = active.get(key, 0)
            active[key] = len(jobs[key]["ids"]) if take else old+1
            allocations += ceil(active[key]/size) - ceil(old/size)
            counts[key] += 1
            first.setdefault(key, ms)
            # Pages are acquired one request at a time, even within the same forward.
            capacity = sum(ceil(n/size)*size for n in active.values())
            peak = max(peak, capacity)
            waste = max(waste, capacity-sum(active.values()))
        for key in batch:
            if counts[key] == len(tokens[key]):
                del active[key]
                end[key] = ms
    require(not waiting and not active and first == run["first"] and end == run["end"]
            and isfinite(run["ms"]), "Incomplete replay")
    require(run["pool_bytes"] == width*512*28672 and peak == run["peak_slots"]
            and waste == run["peak_waste"] and run["reuses"] == max(0, allocations-width*512//size),
            "Page accounting")
    return dict(tps=round(sum(counts.values())*1000/run["ms"], 2),
                first_ms=round(median(first.values()), 2),
                p95_ms=round(sorted(end.values())[ceil(.95*len(end))-1], 2),
                peak_slots=peak, waste_slots=waste, page_reuses=run["reuses"],
                mismatches=[k for k in keys if tokens[k] != oracle[k]])


def burst(data):
    verify_env(data["env"], 97, ["pages.py", "runtime.py", "benchmark.py"])
    require(data["policies"] == POLICIES and data["context"] == 512, "Bad policies")
    rng = random.Random(97)
    result = {}
    for name, caps in [("mixed", [32, 4, 8, 16]), ("uniform", [12])]:
        w = data["workloads"][name]
        keys = cases(name == "uniform")
        require([q["key"] for q in w["requests"]] == keys and set(keys) == set(w["oracle"]),
                "Wrong questions")
        for i, q in enumerate(w["requests"]):
            require(q["limit"] == caps[i % len(caps)] and 0 < len(q["ids"]) <= 513-q["limit"]
                    and all(map(valid_token, q["ids"])), "Bad prompt or cap")
            seq = w["oracle"][q["key"]]
            require(0 < len(seq) <= q["limit"] and all(map(valid_token, seq))
                    and not set(data["eos"]).intersection(seq[:-1])
                    and (seq[-1] in data["eos"] or len(seq) == q["limit"]), "Bad oracle")
        schedule = [(r, p) for r in range(3) for p in rng.sample(list(POLICIES), 4)]
        require([(r["round"], r["policy"]) for r in w["runs"]] == schedule, "Run order")
        result[name] = {}
        for policy in POLICIES:
            runs = [replay(r, w["requests"], w["oracle"], data["eos"])
                    for r in w["runs"] if r["policy"] == policy]
            stats = {k: median(r[k] for r in runs) for k in runs[0] if k != "mismatches"}
            stats.update(rounds=runs, compared=len(keys)*3,
                         differences=sum(len(r["mismatches"]) for r in runs))
            result[name][policy] = stats
    return result


def capacity(data):
    verify_env(data["env"], 103, ["pages.py", "runtime.py", "benchmark.py", "capacity.py", "burst.json"])
    source = read(ROOT/"serving/burst.json")
    rng = random.Random(103)
    result = {}
    for name in ("mixed", "uniform", "skew"):
        w = data["workloads"][name]
        if name == "skew":
            lengths, limits = [480, 64, 80, 96, 112, 128, 144, 160], [8]*8
            require(set(w["oracle"]) == {"S"+str(i) for i in range(8)}, "Missing skew inputs")
        else:
            original = source["workloads"][name]
            lengths = [len(q["ids"]) for q in original["requests"]]
            limits = [q["limit"] for q in original["requests"]]
            require(w["oracle"] == original["oracle"], "Different reference")
        require(lengths == w["lengths"], "Changed lengths")
        bounds = sorted((n+cap-1 for n, cap in zip(lengths, limits)), reverse=True)
        slots = dict(full=2048, tight=4*max(bounds), pages=sum(16*ceil(n/16) for n in bounds[:4]))
        require([r["mode"] for r in w["runs"]] == rng.sample(list(slots), 3), "Capacity order")
        result[name] = {}
        for r in w["runs"]:
            n = slots[r["mode"]]
            require(0 < r["peak_slots"] <= n and r["pool_bytes"] == n*28672
                    and r["delta"] >= r["pool_bytes"] and set(r["tokens"]) == set(w["oracle"]),
                    "Pool measurement")
            result[name][r["mode"]] = dict(slots=n, allocated_mib=round(r["delta"]/2**20, 3),
                differences=sum(t != r["tokens"][k] for k, t in w["oracle"].items()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Directory with fresh dispatch.json and burst.json")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.input and args.write:
        parser.error("Fresh runs cannot overwrite the demo")
    folder = args.input or ROOT / "serving"
    summary = dict(dispatch=dispatch(read(folder/"dispatch.json")), **burst(read(folder/"burst.json")))
    if not args.input or (folder/"capacity.json").exists():
        summary["capacity"] = capacity(read(folder/"capacity.json"))
    output = ROOT / "results/serving.json"
    if args.write:
        output.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8", newline="\n")
    if not args.input:
        require(summary == read(output), "Browser data out of date")
    print(json.dumps(summary, indent=2))

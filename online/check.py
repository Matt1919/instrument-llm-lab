"""Rebuild open-loop metrics with the standard library. Never drop failed requests."""
from collections import defaultdict
from hashlib import sha256
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import argparse
import json

from .design import design, POLICIES, LOADS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(ok, why):
    if not ok:
        raise ValueError(why)


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def ranks(values):
    order = sorted(values)
    return {f"p{p}": round(order[ceil(len(order)*p/100)-1], 2) if order else None
            for p in (50, 95, 99)}


def valid(seq):
    return all(type(t) is int and 0 <= t < 151936 for t in seq)


def summarize(runs, oracle):
    first, gaps, durations, queue, lateness, rates = [], [], [], [], [], []
    failures, diffs, paired = [], [], []
    n = 0
    for run in runs:
        rows = run["rows"]
        total = 0
        per_gap = []
        for r in rows:
            n += 1
            require(isfinite(r["sent"]) and r["sent"] >= 0, "Invalid start")
            lateness.append(r["sent"]-r["offset"])
            seq, ts = r["tokens"], r["times"]
            require(len(seq) == len(ts) and valid(seq), "Invalid events")
            require(all(isfinite(t) and t > 0 for t in ts) and ts == sorted(ts), "Timing order")
            if "error" in r:
                failures.append([run["seed"], r["key"], r["error"]])
                continue
            require(0 < len(seq) <= 12 and 0 <= r["queue"] <= ts[0]+.001, "Response")
            if seq != oracle[r["key"]]:
                diffs.append([run["seed"], r["key"]])
            total += len(seq)
            queue.append(r["queue"])
            first.append(ts[0])
            durations.append(ts[-1])
            per_gap.extend(b-a for a, b in zip(ts, ts[1:]))
        gaps.extend(per_gap)
        # Incomplete traces are retained. Their throughput is undefined.
        if all("error" not in r for r in rows):
            span = max(r["sent"]+r["times"][-1] for r in rows)-min(r["sent"] for r in rows)
            rates.append(total*1000/span)
            paired.append(dict(seed=run["seed"], tps=round(rates[-1], 2),
                               gap95=ranks(per_gap)["p95"]))
    return dict(requests=n, completed=len(first), failures=failures, mismatch=diffs,
                queue=ranks(queue), first=ranks(first), gap=ranks(gaps), gap_count=len(gaps),
                completion=ranks(durations), send_lag=ranks(lateness),
                tps=round(median(rates), 2) if rates else None, seeds=paired)


def verify(header, records, other=False):
    cases = [x["id"] for x in lines(ROOT/"data/cases.jsonl") if x["split"] == "test"]
    expected = [(seed, name, keys, times, p) for seed, name, keys, times, order in design(cases)
                for p in (["vllm"] if other else order)]
    require(len(expected) == len(records), "Incomplete grid")
    jobs, oracle = header["jobs"], header["oracle"]
    require(set(jobs) == set(oracle) == {k for _, _, keys, _, _ in expected for k in keys},
            "Unexpected requests")
    for key, q in jobs.items():
        require(q["key"] == key and q["limit"] == 12 and 0 < len(q["ids"]) <= 2037
                and valid(q["ids"]), "Invalid query")
        seq = oracle[key]
        require(0 < len(seq) <= 12 and valid(seq) and not set(header["eos"]).intersection(seq[:-1])
                and (len(seq) == 12 or seq[-1] in header["eos"]), "Native oracle stopping")
    groups = defaultdict(list)
    for (seed, name, keys, times, policy), run in zip(expected, records):
        require((run["seed"], run["load"], run["policy"]) == (seed, name, policy), "Grid order")
        require([(r["key"], r["offset"]) for r in run["rows"]] == list(zip(keys, times)),
                "Different input or deadline")
        groups[name, policy].append(run)
    return {name: {p: summarize(groups[name, p], oracle) for p in (["vllm"] if other else POLICIES)}
            for name in LOADS}


def check(folder):
    header, *native = lines(folder/"http.jsonl")
    require(not header["smoke"], "Smoke run")
    ref = json.loads((ROOT/"prefix/sweep.json").read_text())["env"]
    env = header["env"]
    for key in ("weights", "tokenizer", "template", "model", "dtype"):
        require(env[key] == ref[key], key)
    names = {"online/"+n+".py" for n in ["engine", "design", "transport", "bench"]}
    names.update("serving/"+n+".py" for n in ["common", "pages", "runtime", "benchmark"])
    names.update(["tasks.py", "data/cases.jsonl", "experiments/data/fresh.jsonl"])
    require(set(env["hashes"]) == names, "Source manifest")
    for name in names:
        require(sha256((ROOT/name).read_bytes()).hexdigest() == env["hashes"][name], name)
    results = verify(header, native)
    if (folder/"vllm.jsonl").exists():
        meta, *other = lines(folder/"vllm.jsonl")
        require(meta["source"] == sha256((folder/"http.jsonl").read_bytes()).hexdigest(),
                "vLLM replay source")
        require(meta["runner"] == sha256((HERE/"compare.py").read_bytes()).hexdigest(),
                "vLLM runner")
        for key in ("weights", "tokenizer", "template", "gpu"):
            require(meta[key] == env[key], key)
        for key, expected in dict(max_num_seqs=4, max_model_len=2048, dtype="float16",
                                  enable_prefix_caching=False, enforce_eager=True,
                                  async_scheduling=False, tensor_parallel_size=1,
                                  max_num_batched_tokens=2048, seed=211).items():
            require(meta["config"][key] == expected, "vLLM config " + key)
        for name, data in verify(header, other, True).items():
            results[name].update(data)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.input and args.write:
        cli.error("Choose a local run or regenerate the published data")
    data = check(args.input or HERE)
    dest = ROOT/"results/online.json"
    if args.write:
        dest.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    if not args.input:
        require(data == json.loads(dest.read_text(encoding="utf8")), "Stale demo data")
    for name, group in data.items():
        for p, row in group.items():
            print(name, p, row["completed"], len(row["mismatch"]), row["first"]["p95"],
                  row["gap"]["p95"], row["completion"]["p95"], row["tps"])

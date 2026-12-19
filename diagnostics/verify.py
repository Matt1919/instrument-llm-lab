"""Offline audit of raw samples. Optional --sources validates local weights, repo source and original tokens."""

import hashlib
import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for x in iter(lambda: f.read(4 << 20), b""):
            h.update(x)
    return h.hexdigest()


s = read("summary.json")
assert s["tests"] == [6, 5, 17]
for key in ["q25", "q35"]:
    r = read(key + "/results/qwen35-adaptive-paired/results.json")
    assert len(r["results"]) == 4 and sum(len(i["correctness"]) for i in r["results"]) == 71
    for row, est in zip(r["results"], s["pairs"][key]):
        assert all(a["finite_match"] and a["top1_match"] for a in row["correctness"])
        assert row["case"] == est["case"] and len(row["pairs"]) == 30
        assert [z["order"] for z in row["pairs"]] == [
            ["dense", "adaptive"],
            ["adaptive", "dense"],
        ] * 15
        for met in ("wall", "gpu"):
            assert (
                abs(
                    st.median(
                        t["dense"][met + "_decode_mean_ms"]
                        / t["adaptive"][met + "_decode_mean_ms"]
                        for t in row["pairs"]
                    )
                    - est[met][0]
                )
                < 0.000006
            )
assert len(s["q35_block"]) == 15
print(
    "PASS 28 correctness cases, 142 forced steps, 240 pairs in AB/BA order, 15 Q35 block scenarios"
)
ps = read("instrument-predictions.json")
assert len(ps) == 36 and all(
    all(r["equal"]) and all(r["top1"]) and r["valid"] and r["steps"][r["select_step"]][0] == 12
    for r in ps
)
assert s["probe"]["passed"] == sum(r["greedy"] == r["gold"] for r in ps)
mix = read("mixed-head.json")
assert [r["free"] for r in mix] == list(range(5))
for r in mix:
    assert (
        len(r["times"]) == 45
        and len(r["checks"]) == 18
        and all(a and b for k, a, b in r["checks"])
    )
    for k in ("dense", "gsp", "split"):
        assert round(st.median(z[k][0] for z in r["times"]), 4) == r["summary"][k]
print(
    "PASS 36 probes,",
    sum(len(r["steps"]) for r in ps),
    "steps, 90 batch comparisons, 225 head trials",
)
http = [
    json.loads(line)
    for line in Path("http-local.jsonl").read_text(encoding="utf8").splitlines()
]
matrix = {(r["seed"], r["load"], r["policy"]) for r in http}
assert (
    matrix
    == {
        (seed, load, p)
        for seed in range(211, 216)
        for load in ("high", "burst")
        for p in ("whole", "c128", "skip128")
    }
    and len(http) == 30
)
oracle = {}
for rec in http:
    assert not rec["errors"] and len(rec["rows"]) == 6
    for row in rec["rows"]:
        assert (
            len(row["times"]) == len(row["tokens"]) > 0 and sorted(row["times"]) == row["times"]
        )
        assert oracle.setdefault(row["key"], row["tokens"]) == row["tokens"]
pad = read("padding.json")
assert len(pad) == 10 and {(p["seed"], p["rep"]) for p in pad} == {
    (i, j) for i in range(211, 216) for j in range(2)
}
for p in pad:
    for k in ["mixed", "grouped"]:
        assert p[k]["verified"] == 4 and p[k]["counts"] == [len(oracle[x]) for x in p["keys"]]
for k in ["prefill", "complete"]:
    assert (
        round(100 * (1 - st.median(p["grouped"][k] / p["mixed"][k] for p in pad)), 2)
        == s["grouping"][k]["paired_reduction_pct"]
    )
assert len(read("lab-times.json")) == 32
pr = read("lab-profiler.json")
assert len(pr) == 8 and all(p["steps"] == 1 and p["attributed_us"] > 0 for p in pr)
kv = read("kv-attribution.json")
assert len(kv) == 8 and all(p["counts"]["repeat_kv"] == 56 for p in kv)
print(
    "PASS 30 traces, 180 responses,",
    len(oracle),
    "unique job IDs, 10 matched grouping trials, 32 timings and 16 operator profiles",
)
if "--sources" in sys.argv:
    il = Path(os.environ["ILAB"])
    ref = json.loads((il / "online/http.jsonl").read_text(encoding="utf8").splitlines()[0])
    assert all(v == ref["oracle"][k] for k, v in oracle.items())
    for path, h in ref["env"]["hashes"].items():
        assert sha(il / path) == h, path
    for r, h in [
        (il, "1fddcc6d933b5e470af01946262721efb6aee612"),
        ("gsp", "840d17ad198c61b6f4da4c6f9c57ffccbce21e9a"),
    ]:
        assert (
            subprocess.check_output(
                ["git", "-C", str(r), "rev-parse", "HEAD"], text=True
            ).strip()
            == h
        )
    for obj in read("qwen35/manifest.json"):
        if obj.get("lfs"):
            file = Path("qwen35") / obj["rfilename"]
            assert sha(file) == obj["lfs"]["sha256"]
    env = read("lab-env.json")["env"]
    assert sha(Path(os.environ["GSP_MODEL"]) / "model.safetensors") == env["weights"]
    print(
        "PASS local source hashes",
        len(ref["env"]["hashes"]),
        "original token oracle, two Git commits and model weight digests",
    )

import json
import random
import statistics as st
from pathlib import Path


def js(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def ci(a, n=10000):
    r = random.Random(20260928)
    z = sorted(st.median(r.choices(a, k=len(a))) for i in range(n))
    return [round(x, 5) for x in [st.median(a), z[int(0.025 * n)], z[int(0.975 * n)]]]


out = {}
for key in ["q25", "q35"]:
    p = Path(key + "/results/qwen35-adaptive-paired/results.json")
    if not p.exists():
        continue
    out[key] = []
    for r in js(p)["results"]:
        ps = r["pairs"]
        assert len(ps) == 30 and all(
            x["finite_match"] and x["top1_match"] for x in r["correctness"]
        )
        o = {"case": r["case"], "n_steps": len(r["correctness"]), "n_pairs": len(ps)}
        for t in ["gpu", "wall"]:
            o[t] = ci([a[t + "_speedup"] for a in ps])
            o[t + "_wins"] = sum(a[t + "_speedup"] > 1 for a in ps)
            o[t + "_dense_adaptive_ms"] = [
                round(st.median(p[m][t + "_decode_mean_ms"] for p in ps), 4)
                for m in ["dense", "adaptive"]
            ]
        print(
            key,
            o["case"],
            o["n_steps"],
            o["gpu"],
            o["wall"],
            o["wall_wins"],
            o["wall_dense_adaptive_ms"],
        )
        out[key].append(o)
Path("pair_stats.json").write_text(json.dumps(out, indent=2))

"""Compute speedups and paired bootstrap intervals from raw GPU logs with Python's standard library."""

import json
import random
import statistics as st
from pathlib import Path

R = Path("results")
PAGED = ("folded", "native", "repeat")
RESIDENT = ("resident", "resident_folded")
MODES = ("graph", "eager", "step")
CAL = {"lab-mix", "B1-T256", "B4-T1024"}
N = 2000


def load(stem):
    return json.loads((R / (stem + ".json")).read_text(encoding="utf8"))


def save(path, s):
    Path(path).write_text(s.rstrip() + "\n", encoding="utf8", newline="\n")


def describe(block, step, seed):
    """Ratio of medians. Resample paired rounds, reselecting best SDPA each time."""
    rows = block["samples"]
    pool = ("folded",) if step else PAGED
    rng = random.Random(seed)
    methods = [*pool, "paged", "unsplit64"]
    if not step:
        methods.append("unsplit32")
    cols = {m: [r[m] for r in rows] for m in methods}

    def stats(idx):
        x = {k: st.median(col[i] for i in idx) for k, col in cols.items()}
        base = min(x[k] for k in pool)
        values = (base / x["paged"], base / x["unsplit64"], x["unsplit64"] / x["paged"])
        return values if step else values + (x["unsplit32"] / x["paged"],)

    ix = range(len(rows))
    main = stats(ix)
    boots = list(zip(*(stats(rng.choices(ix, k=len(rows))) for _ in range(N))))
    measures = {}
    for name, est, vals in zip(("split", "single", "vs_single", "same_tile"), main, boots):
        q = st.quantiles(vals, n=40, method="inclusive")
        measures[name] = dict(ratio=est, lo=q[0], hi=q[-1])
    key = min(pool, key=block["us"].get)
    return dict(base=key, us=block["us"], **measures)


def overall(rows):
    result = {}
    for metric in ("split", "single", "vs_single", "same_tile"):
        if metric not in rows[0]:
            continue
        result[metric] = dict(
            gm=st.geometric_mean(r[metric]["ratio"] for r in rows),
            wins=sum(r[metric]["ratio"] > 1 for r in rows),
            below=sum(r[metric]["hi"] < 1 for r in rows),
            above=sum(r[metric]["lo"] > 1 for r in rows),
            n=len(rows),
        )
    return result


def process():
    bench, step, prof, model = [load(x) for x in ("bench", "step", "profile", "model")]
    rows = {key: [] for key in MODES}
    for m, mode in enumerate(MODES):
        for i, c in enumerate((step if mode == "step" else bench)["cases"]):
            rec = describe(c if m == 2 else c[mode], m == 2, 412 + m * 100 + i)
            rec.update(case=c["case"], lengths=c["lengths"], calibration=c["case"] in CAL)
            rows[mode].append(rec)
    aggregates = {m: overall(rs) for m, rs in rows.items()}
    unseen = {
        m: overall([r for r in rs if not r["calibration"]])
        for m, rs in rows.items()
        if m != "step"
    }
    trace = {}
    for name, path in prof["paths"].items():
        trace[name] = dict(
            device_activities=sum(path["kernel_counts"].values()) / prof["calls"],
            peak_extra=path["peak_increment_bytes"],
            scratch=prof["shape"]["scratch_bytes"] if name == "paged" else 0,
        )
    layers = [layer for group in model["groups"] for layer in group["layers"]]
    tokens = [
        (a, b) for g in model["groups"] for a, b in zip(g["second_sdpa"], g["second_triton"])
    ]
    check = dict(
        synthetic=max(c["max_abs"]["paged"] for c in bench["cases"]),
        model_max=max(layer["max_abs"] for layer in layers),
        max_layer_rms=max(layer["rms"] for layer in layers),
        max_logit_diff=max(g["max_logit_diff"] for g in model["groups"]),
        layer_checks=len(layers),
        layers_ok=sum(layer["close"] for layer in layers),
        matched=sum(a == b for a, b in tokens),
        prompts=len(tokens),
    )
    return dict(
        environment=bench["environment"],
        rounds=bench["rounds"],
        inner=bench["inner"],
        boot=N,
        checks=check,
        profile=trace,
        totals=aggregates,
        unseen=unseen,
        rows=rows,
    )

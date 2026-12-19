"""Offline consistency checks. Run from the project root with Python 3.11+."""

import csv
import math
import statistics as st
import xml.etree.ElementTree as ET
from pathlib import Path

import analysis as report


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def same(a, b):
    if isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
    if isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], v) for k, v in b.items())
    return a == b


def validate():
    bench, calibration, step, model, profile, summary = map(
        report.load, ("bench", "calibration", "step", "model", "profile", "summary")
    )
    check(
        all(
            z["environment"] == model["env"]
            for z in (bench, calibration, step, profile, summary)
        ),
        "mixed software or GPU",
    )
    check(len(calibration["cases"]) == 3, "incomplete calibration")
    check(len(bench["cases"]) == 16 and len(step["cases"]) == 4, "incomplete cases")
    check(len({c["case"] for c in bench["cases"]}) == 16, "duplicate cases")
    for c in bench["cases"]:
        check(all(math.isfinite(n) and n >= 0 for n in c["max_abs"].values()), "bad error")
        check(c["scratch_bytes"] == len(c["lengths"]) * 12 * c["splits"] * 129 * 4, "scratch")
    for mode in report.MODES:
        proxy = mode == "step"
        for c in (step if proxy else bench)["cases"]:
            block = c if proxy else c[mode]
            rows = block["samples"]
            check(len(rows) == (c["rounds"] if proxy else bench["rounds"]), "missing rounds")
            check(len(block["us"]) == (3 if proxy else 8), "missing method")
            for k, v in block["us"].items():
                col = [row[k] for row in rows]
                check(all(math.isfinite(x) and x > 0 for x in col), "invalid time")
                check(round(st.median(col), 4) == v, "median differs")
            if proxy:
                check(c["layers"] == 28, "incorrect number of layers")
    check(len(model["groups"]) == 5, "incomplete model check")
    check(len({k for g in model["groups"] for k in g["keys"]}) == 19, "unexpected prompts")
    for g in model["groups"]:
        check(len(g["keys"]) == len(g["second_sdpa"]) == len(g["second_triton"]), "token count")
        check(g["second_sdpa"] == g["second_triton"], "greedy mismatch")
        check([z["layer"] for z in g["layers"]] == list(range(28)), "layer sequence")
        check(all(z["close"] for z in g["layers"]), "failed activation check")
    for key in ("paged", "unsplit64", "folded"):
        check(
            sum(profile["paths"][key]["kernel_counts"].values()) >= profile["calls"],
            "missing device activities for " + key,
        )
    check(same(report.process(), summary), "summary differs from raw samples")
    with (report.R / "bench.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 36, "incomplete CSV")
    for x, r in zip(rows, (r for mode in report.MODES for r in summary["rows"][mode])):
        check(x["case"] == r["case"] and float(x["paged_us"]) == r["us"]["paged"], "bad CSV")
        check(float(x["split_ratio"]) == round(r["split"]["ratio"], 6), "incorrect ratio")
    from report import render

    for name, content in render(summary).items():
        check(
            Path(name).read_text(encoding="utf8").strip() == content.strip(),
            "stale " + str(name),
        )
        if str(name).endswith(".svg"):
            ET.parse(name)
    print("PASS: 16 x 2 layer benchmarks, 4 step proxies, 19 prompts, 140 layer checks.")
    print("PASS: medians, paired intervals, summaries, CSV, embedded data and SVG syntax.")


if __name__ == "__main__":
    validate()

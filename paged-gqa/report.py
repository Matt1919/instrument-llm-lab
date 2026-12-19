"""Generate tables and figures from the saved benchmark. No GPU dependencies."""

import csv
import json
from pathlib import Path

from analysis import R, process, save

from figures import plot, result_table


def table(data):
    keys = [
        "mode",
        "case",
        "lengths",
        "calibration",
        "base",
        "paged",
        "unsplit64",
        "unsplit32",
        "folded",
        "native",
        "repeat",
        "resident",
        "resident_folded",
    ]
    labels = ("split", "single", "vs_single", "same_tile")
    with (R / "bench.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(
            [x + "_us" if i >= 5 else x for i, x in enumerate(keys)]
            + [x + "_" + s for x in labels for s in ("ratio", "lo", "hi")]
        )
        for m, rows in data["rows"].items():
            for r in rows:
                line = [
                    m,
                    r["case"],
                    " ".join(map(str, r["lengths"])),
                    r["calibration"],
                    r["base"],
                ]
                line.extend(r["us"].get(k, "") for k in keys[5:])
                line.extend(
                    round(r[n][s], 6) if n in r else ""
                    for n in labels
                    for s in ("ratio", "lo", "hi")
                )
                w.writerow(line)


def render(data):
    from html import escape

    results = {}
    for batch in [1, 2, 4, 8]:
        results[R / f"latency-b{batch}.svg"] = plot(data, batch)
    results[R / "comparison.svg"] = result_table(data)
    # Render all configurations as ordinary HTML, including for offline readers.
    template = Path("page.template.html").read_text(encoding="utf8")
    for mode, label in (
        ("graph", "CUDA Graph"),
        ("eager", "Eager"),
        ("step", "28 layers plus setup"),
    ):
        lines = []
        for row in data["rows"][mode]:
            name = row["case"]
            inputs = row["lengths"]
            ctx = (
                f"{len(inputs)} × {inputs[0]}"
                if len(set(inputs)) == 1
                else ", ".join(map(str, inputs))
            )
            u = row["us"]
            sd = row["base"]
            div = 1000 if mode == "step" else 1
            cells = [escape(name), escape(ctx), sd] + [
                f"{u[k] / div:.3f}" for k in (sd, "unsplit64", "paged")
            ]
            for k in ("single", "split"):
                x = row[k]
                cells.append(f"{x['ratio']:.2f} ({x['lo']:.2f}–{x['hi']:.2f})")
            lines.append(
                '<tr><th scope="row">'
                + cells[0]
                + "</th>"
                + "".join("<td>" + c + "</td>" for c in cells[1:])
                + "</tr>"
            )
        unit = "ms" if div == 1000 else "µs"
        header = [
            "Case",
            "Visible tokens",
            "Control",
            "SDPA",
            "1 pass · 64",
            "Split · 32",
            "1 pass vs SDPA",
            "Split vs SDPA",
        ]
        body = (
            "<table><caption>"
            + label
            + " · "
            + unit
            + "</caption><thead><tr>"
            + "".join('<th scope="col">' + a + "</th>" for a in header)
            + "</tr></thead><tbody>"
            + "\n".join(lines)
            + "</tbody></table>"
        )
        template = template.replace("{{" + mode + "}}", body)
    short = []
    for key, label in (("folded", "SDPA"), ("unsplit64", "One pass"), ("paged", "Split KV")):
        entries = []
        for mode in ("graph", "eager", "step"):
            case = next(r for r in data["rows"][mode] if r["case"] == "lab-mix")
            value = case["us"][key] / (1000 if mode == "step" else 1)
            entries.append(f"<td>{value:.3f}</td>")
        short.append(f"<tr><th scope='row'>{label}</th>" + "".join(entries) + "</tr>")
    compact = (
        "<table><caption>Table 1. Median decode latency</caption><thead><tr>"
        "<th>Method</th><th>Graph<br>µs</th><th>Eager<br>µs</th><th>28 layers<br>ms</th>"
        "</tr></thead><tbody>" + "".join(short) + "</tbody></table>"
    )
    results[Path("index.html")] = template.replace("{{compact}}", compact)
    return results


if __name__ == "__main__":
    data = process()
    save(R / "summary.json", json.dumps(data, indent=2, allow_nan=False))
    table(data)
    for name, content in render(data).items():
        save(name, content)

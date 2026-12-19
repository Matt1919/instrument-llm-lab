"""Self-contained vector figures for the paper and GitHub README."""

import math
from html import escape

COLOURS = ("#37495a", "#b05527", "#00756e")
SERIES = ("folded", "unsplit64", "paged")


class Figure:
    def __init__(self, title, h):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{h}" viewBox="0 0 800 {h}" role="img">',
            f"<title>{escape(title)}</title>",
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Times New Roman, Liberation Serif, Times, serif" font-size="16" fill="#152632">',
        ]

    def text(self, x, y, s, align="start", size=16, bold=False, colour="#152632"):
        self.lines.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{colour}">{escape(str(s))}</text>'
        )

    def line(self, x, y, u, v, width=1, colour="#1d2b36", dash="none"):
        self.lines.append(
            f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def dot(self, x, y, i):
        if i == 0:
            shape = f'<circle cx="{x}" cy="{y}" r="4.3"'
        elif i == 1:
            shape = f'<rect x="{x - 4}" y="{y - 4}" width="8" height="8"'
        else:
            shape = f'<path d="M{x} {y - 5.5}l5.7 9.5h-11.4Z"'
        self.lines.append(shape + f' fill="{COLOURS[i]}" stroke="white" stroke-width="0.8"/>')

    def finish(self):
        return "\n".join(self.lines + ["</g></svg>"])


def result_table(data):
    fig = Figure("Table 1. Median latency for a long prompt and three short prompts.", 236)
    fig.text(
        400,
        24,
        "Table 1.  Decode latency for four requests of unequal length",
        "middle",
        18,
        True,
    )
    xs = (20, 493, 635, 775)
    for y, width in ((40, 1.8), (74, 0.85), (183, 1.8)):
        fig.line(17, y, 783, y, width)
    for i, label in enumerate(["Implementation", "Graph (µs)", "Eager (µs)", "28 layers (ms)"]):
        fig.text(xs[i], 63, label, "end" if i else "start", 16, True)
    for i, (key, name) in enumerate(
        zip(
            SERIES,
            (
                "Page gather + folded SDPA",
                "Triton, one pass (64-token tiles)",
                "Triton, split KV (32-token tiles)",
            ),
        )
    ):
        y = 101 + 33 * i
        fig.text(xs[0], y, name)
        for j, m in enumerate(("graph", "eager", "step")):
            case = next(r for r in data["rows"][m] if r["case"] == "lab-mix")
            us = case["us"]
            divisor = 1000 if m == "step" else 1
            fig.text(
                xs[j + 1],
                y,
                f"{us[key] / divisor:.3f}",
                "end",
                16,
                us[key] == min(us[s] for s in SERIES),
            )
    fig.text(
        19,
        205,
        "Visible tokens per request: 1,712, 226, 225 and 257. Each entry is the median of 35 rounds.",
        size=14,
    )
    fig.text(
        19,
        224,
        "Graph and eager time one layer. The last column includes plan setup and 28 independent attention calls.",
        size=14,
    )
    return fig.finish()


def plot(data, batch):
    fig = Figure(f"Median latency for batch {batch}. All curves use paged KV inputs.", 330)
    styles = ("5 4", "8 3 2 3", "none")
    for i, (x, title) in enumerate(
        zip((91, 354, 555), ("Page gather + folded SDPA", "One pass · 64", "Split KV · 32"))
    ):
        fig.line(x, 20, x + 34, 20, 2, COLOURS[i], styles[i])
        fig.dot(x + 17, 20, i)
        fig.text(x + 43, 25, title)
    lengths = (256, 1024, 2048)
    for pane, mode in enumerate(("graph", "eager")):
        rows = [
            next(r["us"] for r in data["rows"][mode] if r["case"] == f"B{batch}-T{n}")
            for n in lengths
        ]
        x0 = 58 + 393 * pane
        fig.text(
            x0 + 150,
            58,
            ["(a) CUDA Graph replay", "(b) Eager dispatch"][pane],
            "middle",
            18,
            True,
        )
        fig.text(x0 - 8, 61, "µs", "end", 15)

        # The log time axis keeps both the short and long contexts legible.
        def x(n):
            return x0 + 10 + 290 * (n - 256) / (2048 - 256)

        def y(us):
            return 257 - 176 * math.log2(us / 4) / 6

        for tick in (4, 8, 16, 32, 64, 128, 256):
            fig.line(x0 - 4, y(tick), x0 + 312, y(tick), 0.8, "#d1d8dc")
            fig.text(x0 - 8, y(tick) + 5, tick, "end", 15)
        fig.line(x0, 81, x0, 257)
        fig.line(x0, 257, x0 + 312, 257)
        for n in lengths:
            fig.line(x(n), 257, x(n), 262)
            fig.text(x(n), 280, n, "middle")
        for i, key in enumerate(SERIES):
            points = [(x(n), y(r[key])) for n, r in zip(lengths, rows)]
            for (a, b), (c, d) in zip(points, points[1:]):
                fig.line(a, b, c, d, 2, COLOURS[i], styles[i])
            for a, b in points:
                fig.dot(a, b, i)
    fig.text(
        400,
        313,
        f"Visible tokens per request  ·  batch size {batch}  ·  log₂ latency scale",
        "middle",
        16,
    )
    return fig.finish()

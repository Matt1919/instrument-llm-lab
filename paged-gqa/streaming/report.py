"""Render the offline paper-style summary from audited measurements."""

import argparse
from html import escape

from .audit import DATA, DECODE, HERE, check, prefill_times, read
from .cases import METHODS

NAMES = {
    "original": "Original service",
    "single": "One pass",
    "folded": "Folded SDPA",
    "split": "Split KV",
    "graph-folded": "Graph · folded SDPA",
    "graph-single": "Graph · one pass",
    "graph-split": "Graph · split KV",
    "graph-packed-single": "Packed · one pass",
    "graph-packed-folded": "Packed · folded SDPA",
    "graph-packed-split": "Packed · split KV",
}


def table(title, cols, rows):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in cols)
    body = ""
    for method, numbers in rows:
        cells = "".join(f"<td>{v:,.2f}</td>" for v in numbers)
        body += f'<tr><th scope="row">{NAMES[method]}</th>{cells}</tr>\n'
    return f"""<div class="wide"><table><caption>{title}</caption><thead>
    <tr><th scope="col">Implementation</th>{head}</tr></thead><tbody>{body}</tbody></table></div>"""


def panel(data, load, title, order, chart):
    rows = {r["method"]: r for r in data["http"] if r["load"] == load}
    values = []
    dots = ""
    for name in order:
        row = rows[name]
        values.append(
            (
                name,
                [row["tps"]]
                + [row[k]["p95"] for k in ("first", "gap", "completion", "queue")],
            )
        )
        if chart:
            marks = ""
            for j, seed in enumerate(row["seeds"]):
                label = f"Seed {seed['seed']} · {seed['tps']:.2f} tokens/s"
                marks += f'<i title="{label}" style="left:{seed["tps"] / 2}%;top:{4 + j * 4}px"></i>'
            dots += f"""<div class="row"><span>{NAMES[name]}</span>
            <div class="track">{marks}<em style="left:{row["tps"] / 2}%"></em></div>
            <b>{row["tps"]:.2f}</b></div>"""
    if dots:
        dots = f"""<div class="plot" role="img" aria-label="Individual trace rates and medians in tokens per second">
        {dots}<div class="row"><span></span><div class="scale"><span>0</span><span>50</span>
        <span>100</span><span>150</span><span>200</span></div><small>tok/s</small></div></div>"""
    return dots + table(title, ["tok/s", "First", "Gap", "Finish", "Queue"], values)


def render():
    a, b = [read(DATA / d / "summary.json") for d in ("decode", "prefill")]
    times = prefill_times(DATA / "prefill/prefill.jsonl")
    local = table(
        "Table 2. First step in ms, four requests",
        ["Short", "Mixed"],
        [(m, [times[k][m] for k in ("short", "mixed")]) for m in METHODS],
    )
    full = table(
        "Table 3. Time per decode step in ms, four requests",
        ["Short", "Mixed"],
        [(m, [a["block_ms"][k][m] for k in ("short", "mixed")]) for m in DECODE],
    )
    style = (HERE.parent / "paper.css").read_text(encoding="utf8")
    guide = (HERE / "layout.css").read_text(encoding="utf8")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Serving mixed-length prompts · Instrument LLM Lab</title><style>{style}{guide}</style></head>
<body><header><strong>Instrument LLM Lab</strong><span>Qwen2.5-1.5B-Instruct &nbsp; / &nbsp; RTX 5070</span></header>
<main><h1>How much does prompt padding cost?</h1>
<p class="byline">Four active requests &nbsp; · &nbsp; 16-token pages &nbsp; · &nbsp; FP16 &nbsp; · &nbsp; Greedy decoding</p>
<p>One manual and three short questions occupied 6,844 positions in a padded batch.
Only 2,416 held input tokens. Packing the prompts and avoiding a cache read cut the time to
compute four first tokens from <strong>519 to 153 ms</strong> with the same decode backend.</p>
<h2>What the client sees</h2>
<p>Each dot is a six-request run. The vertical mark and number show the median rate.
Switch between simultaneous arrivals and requests spaced about 62.5 ms apart.</p>
<section>
<input id="burst" type="radio" name="schedule" checked><label for="burst">Burst</label>
<input id="high" type="radio" name="schedule"><label for="high">Staggered</label>
<article id="bursts">{panel(b, "burst", "Table 1a. Burst arrivals", METHODS, True)}</article>
<article id="staggered">{panel(b, "high", "Table 1b. Staggered arrivals", METHODS, True)}</article>
<p class="note">Output tokens/s and P95 latency in ms. First, gap and finish come from the HTTP client.
Queue measures time to admission on the server. Each row covers 30 requests.
All packed variants replay the decode graph.</p></section>
<p>Packing improved throughput in all five paired runs under each schedule.
With staggered arrivals the median gain over graph split KV was 5.8%.
With bursts it was 63.1%. Whether the long prompt entered a batch alongside
short prompts varied between runs.</p>
<h2>Separate the first token from the rest</h2>
<p>The same four prompts enter together for each first-step measurement. Position IDs restart at zero
for each sequence. Each sequence has its own causal attention call. The model shares the projections
and feed-forward work across real tokens only.</p>
{local}
<p>During decode the Triton kernels read the history directly from pages. For the mixed case,
graph replay with folded SDPA took 13.16 ms per step. Split KV took 8.83 ms with the same
graph boundary. With only short prompts the one-pass and split kernels were within 0.02 ms.</p>
{full}
<p class="note">Medians of seven repetitions. Table 2 includes prompt processing and first-token selection.
Table 3 times ten decode steps per repetition after prefill. Different manuals were used for these
two tests. Neither includes network traffic or queueing.</p>
<h2>What the comparison covers</h2>
<p>Two experiments returned the expected token IDs for all 720 HTTP requests (8,144 output tokens).
The runs reuse 19 reference prompts and stop at EOS or 12 tokens. Four longer sequences were checked
separately, as were cancellation, page reuse and fallback outside captured shapes.</p>
<p>These measurements cover one Windows desktop, one model and short outputs. They cannot establish a
winner on longer generations. The original service was rerun with the same software in each experiment.</p>
<details><summary>First experiment · all seven decode paths before packing</summary>
{panel(a, "burst", "Table 4a. Burst arrivals, seeds 211–215", DECODE, False)}
{panel(a, "high", "Table 4b. Staggered arrivals, seeds 211–215", DECODE, False)}
</details>
<footer><span>PyTorch 2.11.0 · CUDA 13.0 · Triton 3.6.0 · Transformers 5.7.0</span></footer>
</main></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check()
    html = render()
    out = HERE / "index.html"
    if args.check:
        if out.read_text(encoding="utf8") != html:
            raise ValueError("stale report")
        print("Report verified")
    else:
        out.write_text(html, encoding="utf8", newline="\n")

"""Read-only by default. Rebuild the tables from raw events on a CPU."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from online.check import require
from .analysis import ENGINES, HERE, analyse

LABELS = dict(local="原版", mixed="优化版", vllm="vLLM")
LOADS = dict(high="错峰", burst="突发")
SHAPES = dict(short1="单短", long1="单长", short4="四短", mixed4="一长三短")


def sheet(result):
    out = StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "load",
            "engine",
            "requests",
            "output_tokens",
            "median_tok_s",
            "p95_first_ms",
            "p95_gap_ms",
            "p95_finish_ms",
            "p95_queue_ms",
            "pass1_tok_s",
            "pass2_tok_s",
            "prefill_steps",
            "mixed_steps",
        ]
    )
    for name, group in result["loads"].items():
        for k in ENGINES:
            m = group[k]
            w.writerow(
                [
                    name,
                    k,
                    m["requests"],
                    m["tokens"],
                    m["tps"],
                    *[m[x]["p95"] for x in ("ttft", "tpot", "end", "queue")],
                    *m["pass_tps"],
                    m["prefill_steps"],
                    m["mixed_steps"],
                ]
            )
    return out.getvalue()


def table(header, rows):
    def row(values, tag):
        return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in values) + "</tr>"

    return (
        '<div class="scroll"><table><thead>'
        + row(header, "th")
        + "</thead><tbody>"
        + "".join(row(r, "td") for r in rows)
        + "</tbody></table></div>"
    )


def number(x):
    return f"{x:.2f}"


def gain(x):
    return f"{100 * (x - 1):+.2f}%"


def html(result):
    loads = result["loads"]
    rows = []
    pairs = []
    counts = []
    n = t = 0
    for load, group in loads.items():
        for k in ENGINES:
            m = group[k]
            n += m["requests"]
            t += m["tokens"]
            rows.append(
                [
                    LOADS[load],
                    LABELS[k],
                    number(m["tps"]),
                    *[number(m[x]["p95"]) for x in ("ttft", "tpot", "end", "queue")],
                ]
            )
        for ref in ("local", "vllm"):
            r = group["mixed_over_" + ref]
            pairs.append(
                [
                    LOADS[load],
                    LABELS[ref],
                    gain(r["median_ratio"]),
                    f"{r['wins']} / 10",
                    *[gain(x) for x in r["passes"]],
                ]
            )
        c = group["admission"]
        counts.append(
            [
                LOADS[load],
                c["mixed"],
                c["prompt"],
                c["replay"],
                c["prompt"] - c["replay"],
                f"{100 * c['padding'] / (c['real'] + c['padding']):.1f}%",
            ]
        )
    fixed = [
        [
            SHAPES[shape],
            *[
                number(v[k][metric])
                for metric in ("first_ms", "decode_step_ms")
                for k in ENGINES
            ],
        ]
        for shape, v in result["fixed"].items()
    ]
    q = result["verification"]
    trials = [
        [
            label,
            *[
                number(q["existing_ms"][kind][mode])
                for mode in ("eager", "mix_only", "graphs_only", "both")
            ],
        ]
        for kind, label in [
            ("none", "无插入"),
            ("short", "224 tokens"),
            ("long", "1,720 tokens"),
        ]
    ]
    mem = []
    for k in ENGINES:
        passes = [result["passes"][k + str(i)] for i in (1, 2)]
        mem.append(
            [
                LABELS[k],
                *[
                    round(max(x[key] for x in passes) / 2**20)
                    for key in ("allocated", "peak_http", "peak_reserved")
                ],
                *[number(x["setup_s"]) for x in passes],
            ]
        )
    return (
        (HERE / "template.html")
        .read_text(encoding="utf8")
        .format(
            archive_high=gain(
                loads["high"]["archive_check"]["mixed_over_previous"]["median_ratio"]
            ),
            archive_burst=gain(
                loads["burst"]["archive_check"]["mixed_over_previous"]["median_ratio"]
            ),
            manual=number(result["steps"]["mixed"]["manual"]["median_ms"]),
            manual_ref=number(result["steps"]["vllm"]["manual"]["median_ms"]),
            short=number(result["steps"]["mixed"]["short"]["median_ms"]),
            short_ref=number(result["steps"]["vllm"]["short"]["median_ms"]),
            n=n,
            t=t,
            err=q["max_abs"],
            trials=q["trials"],
            high=gain(loads["high"]["mixed_over_vllm"]["median_ratio"]),
            burst=gain(loads["burst"]["mixed_over_vllm"]["median_ratio"]),
            results=table(
                [
                    "到达",
                    "引擎",
                    "输出 tok/s ↑",
                    "首词 ↓",
                    "词间隔 ↓",
                    "完成 ↓",
                    "排队 ↓",
                ],
                rows,
            ),
            pairs=table(
                ["到达", "对照", "配对增幅", "胜出组数", "第一轮", "第二轮"], pairs
            ),
            stages=table(
                [
                    "输入",
                    "原版首词",
                    "vLLM 首词",
                    "新版首词",
                    "原版解码",
                    "vLLM 解码",
                    "新版解码",
                ],
                fixed,
            ),
            trials_table=table(
                ["新请求", "两项关闭", "只混合", "只回放", "两项开启"], trials
            ),
            memory=table(
                [
                    "引擎",
                    "预热后分配",
                    "HTTP 峰值",
                    "预留峰值",
                    "启动 1 (s)",
                    "启动 2 (s)",
                ],
                mem,
            ),
            graph=table(
                ["到达", "混合步", "含新请求步", "命中图", "回退", "填充比例"], counts
            ),
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=HERE / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = analyse(args.path)
    files = {
        "summary.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
        "http.csv": sheet(result),
        "index.html": html(result),
    }
    for file, data in files.items():
        target = args.path / file
        if file == "index.html" and args.path.resolve() == (HERE / "results").resolve():
            target = HERE / file
        if args.write:
            target.write_text(data, encoding="utf8", newline="\n")
        else:
            require(target.read_text(encoding="utf8") == data, f"stale {file}")
    for k, group in result["loads"].items():
        print(
            k,
            group["mixed"]["tps"],
            group["mixed_over_vllm"]["median_ratio"],
            group["mixed_over_vllm"]["wins"],
        )
    print(
        "Verified six workers, controlled arrivals, matched output IDs and reporting tables"
    )


if __name__ == "__main__":
    main()

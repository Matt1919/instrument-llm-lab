"""Rebuild a portable HTML report and CSV from the raw HTTP and GPU trials."""

import argparse
import csv
import json
from io import StringIO
from pathlib import Path

from mixed.report import gain, number as ms, table
from online.check import require
from .analysis import HERE, ENGINES, analyse

NAMES = dict(mixed="已发布版", vllm="vLLM", chunked="分块共享版")
ARRIVAL = dict(high="错峰", burst="突发")


def sheet(report):
    out = StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "load",
            "engine",
            "n",
            "tokens",
            "median_tok_s",
            "ttft_p95_ms",
            "gap_p95_ms",
            "gap_p99_ms",
            "end_p95_ms",
            "manual_n",
            "manual_first_p50_ms",
            "manual_first_p95_ms",
            "manual_queue_p50_ms",
            "manual_after_queue_p50_ms",
            "manual_finish_p95_ms",
            "over90ms_steps",
            "single_long_ms",
            "existing_ms",
            "incoming_ms",
            "peak_alloc_http_mib",
            "peak_reserved_mib",
            "pass1_tok_s",
            "pass2_tok_s",
        ]
    )
    for load, group in report["loads"].items():
        for k in ENGINES:
            r = group[k]
            m = report["memory"][k]
            a = report["probes"][k]["long"]
            w.writerow(
                [
                    load,
                    k,
                    r["requests"],
                    r["tokens"],
                    r["tps"],
                    r["ttft"]["p95"],
                    r["tpot"]["p95"],
                    r["tpot"]["p99"],
                    r["end"]["p95"],
                    r["manual_n"],
                    r["manual_ttft"]["p50"],
                    r["manual_ttft"]["p95"],
                    r["manual_queue"]["p50"],
                    r["manual_after_queue"]["p50"],
                    r["manual_end"]["p95"],
                    r["slow_steps"],
                    report["fixed"]["long1"][k]["first_ms"],
                    a["existing_ms"],
                    a["new_ms"],
                    round(m["peak_http"] / 2**20, 2),
                    m["peak_reserved"] / 2**20,
                    *r["pass_tps"],
                ]
            )
    return out.getvalue()


def html(report):
    fixed, mem, probes = (report[key] for key in ("fixed", "memory", "probes"))
    long, allocation, requests, manual, paired, passes = [], [], [], [], [], []
    n = t = 0
    for k in ENGINES:
        label = NAMES[k]
        a = probes[k]["long"]
        m = mem[k]
        long.append(
            [
                label,
                ms(fixed["long1"][k]["first_ms"]),
                ms(a["existing_ms"]),
                ms(a["new_ms"]),
                ms(fixed["mixed4"][k]["first_ms"]),
                ms(fixed["mixed4"][k]["total_ms"]),
            ]
        )
        allocation.append(
            [
                label,
                m["graph_pools"],
                *[
                    f"{m[key] / 2**20:,.1f}"
                    for key in ("allocated", "peak_http", "reserved", "peak_reserved")
                ],
            ]
        )
        for i in (1, 2):
            p = report["passes"][f"{k}{i}"]
            passes.append(
                [
                    label,
                    i,
                    ms(p["solo_ms"]),
                    ms(p["long_ms"]["existing_ms"]),
                    ms(p["long_ms"]["new_ms"]),
                    *[
                        ms(report["loads"][mode][k]["pass_tps"][i - 1])
                        for mode in ARRIVAL
                    ],
                ]
            )
    for mode, label in ARRIVAL.items():
        group = report["loads"][mode]
        for k in ENGINES:
            r = group[k]
            n += r["requests"]
            t += r["tokens"]
            requests.append(
                [
                    label,
                    NAMES[k],
                    ms(r["tps"]),
                    ms(r["ttft"]["p95"]),
                    ms(r["tpot"]["p95"]),
                    ms(r["tpot"]["p99"]),
                    ms(r["end"]["p95"]),
                    r["slow_steps"],
                ]
            )
            manual.append(
                [
                    label,
                    NAMES[k],
                    *[
                        ms(r[key][p])
                        for key, p in [
                            ("manual_ttft", "p50"),
                            ("manual_ttft", "p95"),
                            ("manual_queue", "p50"),
                            ("manual_after_queue", "p50"),
                            ("manual_end", "p95"),
                        ]
                    ],
                ]
            )
        for ref in ("mixed", "vllm"):
            r = group["over_" + ref]
            paired.append(
                [
                    label,
                    NAMES[ref],
                    gain(r["median_ratio"]),
                    f"{r['wins']} / 10",
                    *[gain(x) for x in r["passes"]],
                ]
            )

    def delta(a, b):
        return gain(a / b)

    probe = report["sensitivity"]
    checks = []
    for metric, label in [
        ("single", "单长首词"),
        ("existing_ms", "已有流等待"),
        ("new_ms", "插入长请求首词"),
    ]:
        sample = probe[metric]
        checks.append(
            [
                label,
                ms(sample["mixed"]),
                ms(sample["whole"]) if "whole" in sample else "—",
                ms(sample["chunked"]),
                f"{sample['delta_vs_mixed']:+.2f}",
                f"{sample['faster_than_mixed']} / 20",
            ]
        )
    return (
        (HERE / "template.html")
        .read_text(encoding="utf8")
        .format(
            n=n,
            t=t,
            checks=table(
                [
                    "测试",
                    "已发布版",
                    "新版整段",
                    "新版默认",
                    "逐对差值",
                    "快于已发布版",
                ],
                checks,
            ),
            trade_wait=probe["existing_ms"]["delta_vs_whole"],
            trade_first=probe["new_ms"]["delta_vs_whole"],
            err=report["checks"]["max_abs"],
            visits=report["checks"]["visits"],
            wait=delta(
                probes["chunked"]["long"]["existing_ms"],
                probes["mixed"]["long"]["existing_ms"],
            ),
            incoming=delta(
                probes["chunked"]["long"]["new_ms"], probes["mixed"]["long"]["new_ms"]
            ),
            saved=(mem["mixed"]["peak_reserved"] - mem["chunked"]["peak_reserved"])
            // 2**20,
            private=report["private"] // 2**20,
            shared=mem["chunked"]["reserved"] // 2**20,
            pool_delta=(report["private"] - mem["chunked"]["reserved"]) // 2**20,
            long=table(
                [
                    "引擎",
                    "单长首词",
                    "已有流等待",
                    "新长请求首词",
                    "混合全部首词",
                    "混合全部完成",
                ],
                long,
            ),
            memory=table(
                [
                    "引擎",
                    "预填充图池数",
                    "预热后分配",
                    "HTTP 分配峰值",
                    "预热后预留",
                    "预留峰值",
                ],
                allocation,
            ),
            manual=table(
                [
                    "到达",
                    "引擎",
                    "首词 P50",
                    "首词 P95",
                    "排队 P50",
                    "接纳后耗时 P50",
                    "完成 P95",
                ],
                manual,
            ),
            requests=table(
                [
                    "到达",
                    "引擎",
                    "输出 tok/s",
                    "首词 P95",
                    "间隔 P95",
                    "间隔 P99",
                    "完成 P95",
                    "慢步数",
                ],
                requests,
            ),
            comparison=table(
                ["到达", "对照", "配对增幅", "胜出组数", "第一轮", "第二轮"], paired
            ),
            passes=table(
                [
                    "引擎",
                    "轮次",
                    "单长首词",
                    "已有流等待",
                    "新长请求首词",
                    "错峰 tok/s",
                    "突发 tok/s",
                ],
                passes,
            ),
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, nargs="?", default=HERE / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = analyse(args.path)
    outputs = {
        "summary.json": json.dumps(report, indent=2, allow_nan=False) + "\n",
        "measurements.csv": sheet(report),
        "index.html": html(report),
    }
    for name, content in outputs.items():
        target = args.path / name
        if name == "index.html" and args.path.resolve() == (HERE / "results").resolve():
            target = HERE / name
        if args.write:
            target.write_text(content, encoding="utf8", newline="\n")
        else:
            require(target.read_text(encoding="utf8") == content, f"stale {name}")
    print(
        "Checked reference tokens, long prompt probes, memory, throughput, graph pools and report"
    )


if __name__ == "__main__":
    main()

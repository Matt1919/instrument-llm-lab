"""Produce a self-contained offline report and verify its sources."""

import argparse
import json
from .design import HERE
from .analysis import analyse, read, require
from .evidence import csv_text, diagnostics


def table(title, columns, items):
    heads = "".join(f'<th scope="col">{s}</th>' for s in columns)
    cells = ""
    for key, row in items:
        values = "".join(f"<td>{v:.2f}</td>" for v in row)
        cells += f'<tr><th scope="row">{key}</th>{values}</tr>\n'
    return f'<div class="wide"><table><caption>{title}</caption><thead><tr>{heads}</tr></thead><tbody>{cells}</tbody></table></div>'


def service(stats):
    rows = []
    for label, key in [("突发", "burst"), ("错峰", "high")]:
        for engine in ("local", "vllm"):
            row = stats["loads"][key][engine]
            cells = [
                row["tps"],
                row["ttft"]["p95"],
                row["tpot"]["p50"],
                row["tpot"]["p95"],
                row["end"]["p95"],
                row["queue"]["p95"],
            ]
            rows.append(
                (label + " · " + ("本项目" if engine == "local" else "vLLM"), cells)
            )
    return table(
        "表 1　客户端吞吐量与延迟",
        [
            "到达方式",
            "输出 tok/s",
            "首词 P95",
            "间隔 P50",
            "间隔 P95",
            "完成 P95",
            "排队 P95",
        ],
        rows,
    )


def scenario(extras):
    html = ""
    for key, label in [
        ("none", "没有新请求"),
        ("short", "插入短问题 · 224 tokens"),
        ("long", "插入手册 · 1,720 tokens"),
    ]:
        html += f'<div class="group"><b>{label}</b>'
        for name, title in [("local", "本项目"), ("vllm", "vLLM")]:
            ms = extras[name]["arrival"][key]["existing"]
            html += f'<div class="row"><span>{title}</span><div><i class="{name}" style="width:{ms / 1.3:.4f}%"></i></div><strong>{ms:.2f} ms</strong></div>'
        html += "</div>"
    return html


def render(stats, extra):
    shapes = {
        "short1": "单条短问题",
        "long1": "单条长手册",
        "short4": "四条短问题",
        "mixed4": "一长三短",
    }
    pairs = [
        (
            title,
            [
                stats["fixed"][k][m][v]
                for v in ("first_ms", "decode_step_ms")
                for m in ("local", "vllm")
            ],
        )
        for k, title in shapes.items()
    ]
    fixed = table(
        "表 2　固定批次，单位为 ms",
        ["输入", "首词 · 本项目", "首词 · vLLM", "每步 · 本项目", "每步 · vLLM"],
        pairs,
    )
    cap = extra["capture"]

    def deficit(load):
        return 100 * (1 - stats["loads"][load]["local_over_vllm"]["median_ratio"])

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>新请求到来时，生成为什么会停顿？ | Instrument LLM Lab</title>
<style>
*{{box-sizing:border-box}}body{{max-width:890px;padding:26px 28px 50px;margin:auto;color:#192d38;background:white;
font:12pt/1.75 "Times New Roman","Microsoft YaHei",serif}}
header,footer{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;
font:10.5pt/1.6 Arial,sans-serif;border-bottom:1px solid #183841;padding:0 0 12px}}
h1{{font-size:22pt;line-height:1.3;margin:1.2em auto .4em}}h2{{font-size:15pt;margin:1.4em 0 .3em}}
p{{margin:.6em 0}}.note,figcaption{{font-size:10.5pt;color:#46585e;line-height:1.6}}
.wide{{overflow-x:auto;margin-top:16px}}table{{width:100%;border-collapse:collapse;border-block:1.5pt solid #142d38;
font-size:11pt;white-space:nowrap;font-variant-numeric:tabular-nums}}
thead{{border-bottom:.75pt solid #142d38}}td,th{{padding:5px 7px;text-align:right}}tbody th{{font-weight:400}}
th:first-child,caption{{text-align:left}}caption{{font-size:11.5pt;font-weight:bold;padding:0 0 6px}}
figure{{margin:20px 0;break-inside:avoid}}.group{{margin:12px 0;font-size:11pt}}
.row{{display:grid;grid-template-columns:56px 1fr 78px;gap:10px;align-items:center}}
.row div{{background:#f1f4f4}}.row strong{{text-align:right;font-weight:normal}}
i{{display:block;height:9px}}.local{{background:#12685d}}.vllm{{background:#577894}}
footer{{margin-top:28px;padding:12px 0 0;border-bottom:0;border-top:1px solid #193a40}}
@media(max-width:650px){{body{{padding:15px;font-size:11pt}}h1{{font-size:17pt}}h2{{font-size:13pt}}}}
@media print{{@page{{size:A4;margin:14mm}}body{{padding:0;font-size:10.5pt}}h2{{break-after:avoid}}.wide{{break-inside:avoid;overflow:visible}}td,th{{font-size:9pt;padding:3px}}*{{print-color-adjust:exact}}}}
</style></head>
<body><header><strong>Instrument LLM Lab</strong><span>Qwen2.5-1.5B-Instruct　/　RTX 5070　/　FP16</span></header>
<main><h1>新请求到来时，生成为什么会停顿？</h1>
<p>连续生成时，两边通常都在约 8.8 ms 后返回下一个词元。插入一条短问题后，三个原有请求等到下一次输出的时间，本项目为 <b>38.00 ms</b>，vLLM 为 <b>19.92 ms</b>。下一步优先改进短提示词的执行和新旧请求的调度。</p>
<h2>相同请求下的服务表现</h2>
<p>同一台电脑依次运行本项目、vLLM、vLLM、本项目。每轮回放十组请求，每组六条，分别同时发出和按约 62.5 ms 间隔错峰发出。所有 480 次响应的 5,384 个输出词元均匹配存档。两种到达方式下，vLLM 在十组配对比较中均领先。</p>
{service(stats)}
<p class="note">每行 120 次请求。延迟单位为 ms。排队时间从 HTTP 服务入队到取得执行名额。吞吐量取 20 条轨迹的中位数。每组先合并两次重复再求本项目与 vLLM 的吞吐比，按组取中位数，突发落后 {deficit("burst"):.1f}%，错峰落后 {deficit("high"):.1f}%。两种统计口径不能直接互算。</p>
<h2>单独复现新请求插入</h2>
<p>去掉 HTTP，让三个请求各生成两个词元，再插入第四个请求。记录从插入到三个原请求都得到下一个词元的时间。每种情况交错重复 12 次。</p>
<figure>{scenario(extra)}
<figcaption>图 1　原请求等待下一次输出的中位时间，横条使用相同的零起点。没有新请求时两者几乎重合。</figcaption></figure>
<p>插入短问题后，项目先用约 28.84 ms 生成新请求的首词，再继续处理已有请求。vLLM 在同一步返回两组词元。正式 HTTP 测试中，vLLM 有 {extra["vllm"]["mixed"]} 步同时返回首词和后续词元，本项目有 {extra["local"]["mixed"]} 步。差距包含两套实现各自的计算和调度成本。</p>
<p>两边各有 {extra["local"]["gaps"]:,} 次相邻输出。事后按 25 ms 分组，超过这一时长的次数分别为 {extra["local"]["over25"]} 和 {extra["vllm"]["over25"]}。超过 100 ms 的次数分别为 {extra["local"]["over100"]} 和 {extra["vllm"]["over100"]}。差异主要集中在中等长度的停顿。</p>
<h2>拆开首词与连续解码</h2>
{fixed}
<p class="note">每种形状测 14 次，首词包括接收请求和前向计算。后面固定生成十步，每步时间取每次总耗时除以十后的中位数。图回放范围有差异，表中比较的是整个步骤。</p>
<p>另做固定地址实验，保持输入和页表不变。单条短问题的前向计算从 {cap["short1"]["eager"]:.2f} ms 缩短到 {cap["short1"]["graph"]:.2f} ms，单条长手册从 {cap["long1"]["eager"]:.2f} ms 缩短到 {cap["long1"]["graph"]:.2f} ms。这支持优先测试短提示词图回放。真实请求还需更新词元和缓存位置，以上结果没有计入动态输入成本。</p>
<h2>测试范围</h2>
<p class="note">Windows 11 · Python 3.12.14 · PyTorch 2.11.0+cu130 · Transformers 5.7.0 · triton-windows 3.6.0.post26 · vLLM 0.22.1+cu132 社区版。两边各 4 个并发名额，单请求 2,048 个位置，KV 缓存 224 MiB，关闭跨请求前缀复用，预热后同步调度。使用相同的本机 HTTP 客户端及词元序列，至多生成 12 个词元。该结果只适用于所测短请求，不能推断 Linux 服务、长输出或持续满载性能。</p></main>
<footer><span>Matt1919 / instrument-llm-lab</span><span>0884f52 · paired serving benchmark</span></footer></body></html>
"""


def build(path, write):
    stats = analyse(path)
    require(
        json.loads(json.dumps(stats)) == read(path / "summary.json"),
        "summary",
    )
    extra = diagnostics(path, stats["environment"])
    outputs = {
        path / "diagnostics.json": json.dumps(extra, indent=2, allow_nan=False) + "\n",
        path / "http.csv": csv_text(stats),
        HERE / "index.html": render(stats, extra),
    }
    for dest, text in outputs.items():
        if write:
            dest.write_text(text, encoding="utf8", newline="\n")
        else:
            require(dest.read_text(encoding="utf8") == text, dest.name)
    print(
        "Verified both passes, 480 HTTP responses, 112 fixed blocks, 48 graph probes, 72 arrivals and 88 fixed prompts."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    build(HERE / "results", parser.parse_args().write)

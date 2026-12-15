# GPU inference under a burst of requests

[Interactive results](https://matt1919.github.io/instrument-llm-lab/#serving) · [中文摘要](../README.zh-CN.md#批处理和显存分配) · [Experiment plan](PLAN.md) · [Roadmap](ROADMAP.md)

On a single RTX 5070 running Qwen2.5-1.5B-Instruct in FP16, filling free slots between decode steps raised mixed-burst throughput **55.9%** over fixed waves of four. Equal output caps produced identical schedules on the second workload. The [runtime](runtime.py) operates on a queue of tokenized requests. The browser replays data and the interactive single-request HTTP path remains unchanged.

## Scheduling

Each workload arrives at time zero. Serial uses the same one-block-per-request storage path with width one. Fixed waves admit up to four requests, drop finished rows immediately and wait for the last survivor before refilling. Continuous batching admits new prompts between decoding iterations. An admission step performs only prefill, so ongoing decode pauses. All timed four-way policies allocate the same 56 MiB KV pool. The native Transformers DynamicCache run is a correctness reference, outside the timing comparison.

| Workload and policy | Output tokens/s, three rounds | Median tokens/s | Median TTFT (ms) | P95 completion (ms) |
|---|---|---:|---:|---:|
| Mixed · serial | 32.75 / 36.13 / 34.86 | 34.86 | 4,520 | 8,057 |
| Mixed · fixed waves | 65.68 / 68.91 / 70.87 | 68.91 | 2,452 | 4,257 |
| Mixed · continuous | 81.43 / 112.04 / 107.44 | **107.44** | **1,272** | **2,705** |
| Mixed · continuous with pages | 102.80 / 102.85 / 111.74 | 102.85 | 1,346 | 2,829 |
| Equal caps · serial | 36.17 / 32.32 / 34.22 | 34.22 | 1,270 | 2,805 |
| Equal caps · fixed waves | 122.12 / 129.28 / 127.36 | 127.36 | 265 | 754 |
| Equal caps · continuous | 129.73 / 75.70 / 118.22 | 118.22 | 280 | 812 |
| Equal caps · continuous with pages | 113.88 / 115.70 / 78.82 | 113.88 | 304 | 843 |

- Mixed uses the 24 original test questions with output caps cycling through 32, 4, 8 and 16. Equal caps uses the eight follow-ups with a cap of 12. All eight reached 12. The inputs differ between sets. Compare policies **within** each workload.
- One warm-up per policy precedes three shuffled rounds (seed 97). The timer includes queueing, admission, padding, page operations, model work and greedy selection through host receipt. Tokenization, pool allocation and networking are excluded. Throughput counts generated tokens including EOS divided by the whole burst duration. First-token and completion times start at burst arrival. Each reported metric is the median of three round summaries. P95 is nearest-rank and equals the maximum on eight prompts.
- All 384 recorded sequences matched the native per-request reference through EOS or the cap. This is 32 prompts × four policies × three rounds. Short caps can truncate answers. Matching tokens say nothing about task accuracy.
- In the mixed burst, continuous admission cut P95 completion by 36.5% vs fixed waves. The equal-cap control shows substantial timing variation even with identical batch membership. Three repeats on one desktop GPU do not establish a steady-state service level. [Raw requests and steps](burst.json) · [Per-round summaries](../results/serving.json)

## KV storage

[PageTable](pages.py) maps logical positions to owned physical slots, grows a request on demand and returns pages on completion. [Pool](runtime.py) writes real tokens only, applies per-row positions and masks, and gathers dense K/V for SDPA on decode. The persistent state is paged. The attention kernel still consumes dense tensors, with temporary gather overhead.

On the mixed burst, 16-token pages reduced peak occupied capacity from 2,048 to 1,120 slots. Both pools remained allocated. Fragmentation is measured after each individual allocation as owned capacity minus live positions. Peak waste fell from 1,116 to 52 slots. The paged variant was slightly slower by median throughput. No speed advantage is claimed for paging.

### Separate allocation test

The [follow-up](CAPACITY.md) sizes the physical pool before execution. For one request, the maximum cached length equals prompt length plus output cap minus one. For four concurrent requests the page pool needs at most the sum of the four largest bounds rounded up individually to a page. This bound depends on a known queue. The tight fixed policy reserves four copies of the maximum request bound.

| Burst | Four 512-token slots | Tight fixed slots | 16-token pages |
|---|---:|---:|---:|
| Mixed | 56.00 MiB | 32.00 MiB | 32.00 MiB |
| Equal caps | 56.00 MiB | 33.80 MiB | 32.00 MiB |
| Synthetic length skew | 56.00 MiB | 53.27 MiB | 26.69 MiB |

Values measure the change in PyTorch live CUDA allocation around pool construction. They include allocator rounding and exclude weights, runtime temporaries and other processes. These are **pool** bytes, not total peak VRAM. On mixed lengths, sizing the fixed pool already captures the entire measured saving. The synthetic burst uses repeated or truncated token sequences (one 480-token input and seven 64–160-token inputs) to exercise skew. It tests allocation and token parity only. All three pool policies matched their respective references on all 40 requests. [Raw data](capacity.json)

## Attention dispatch

The [earlier control](../prefix/README.md) changed how Transformers constructed its causal mask. This also changed how it passed grouped-query attention (GQA) to PyTorch. The follow-up crosses both switches on identical **uncached** full prompts. The experiment uses the first eight long-manual test questions, two warm-ups per arm and three randomized rounds (seed 73). A separate PyTorch Profiler forward captures calls at each of 28 layers on the first prompt, outside the timing sample.

| Causal mask | KV heads passed to SDPA | Observed ATen path | Median first token |
|---|---:|---|---:|
| Implicit | 2 native | math | 232.53 ms |
| Implicit | 12 expanded | efficient attention | **110.92 ms** |
| Explicit | 2 native | math | 231.49 ms |
| Explicit | 12 expanded | efficient attention | 126.44 ms |

Holding the mask implicit, expanding the KV heads reduced the median by 52.3%. Holding two native KV heads, changing the mask alone moved the median by about 1 ms. All 24 first tokens per arm matched. The [record](dispatch.json) contains operator counts, SDPA arguments and CUDA event aggregates, including 28 CUTLASS attention calls on the implicit expanded path. Kernel aggregates cover the whole profiled forward. The native and expanded representations alter both data movement and backend selection. Performance on other stacks or prompt lengths may differ. The two switches are scoped to this standalone diagnostic.

## Reproduce

Start at the repository root. Use Python 3.11 and the [pinned GPU setup](../README.md#reproduce). Measured with Torch 2.11.0+cu128 and Transformers 4.55.4. The archive check uses only the standard library. CPU model tests need the pinned libraries and no model downloads.

```bash
python serving/check.py
python -m unittest test_serving
python -m serving.dispatch models/target work/dispatch.json
python -m serving.benchmark models/target work/burst.json
python serving/check.py --input work
python -m serving.capacity models/target work/capacity.json
python serving/check.py --input work
```

The capacity replay intentionally uses the committed burst as its frozen source. Each GPU command requires a fresh destination. Archive verification reconstructs the schedule and slot accounting from the recorded steps, checks source hashes, validates the stopping rules and recomputes the demo. `python serving/check.py --write` regenerates the browser summary from the archived inputs only.

### Use the executor on a local queue

```python
from pathlib import Path
from serving.common import load
from serving.runtime import Executor, Request
from tasks import CASES, messages

model, tokenizer, _ = load(Path("models/target"), 97, [])
queue = [Request(q["id"], tuple(tokenizer.apply_chat_template(
    messages(q), tokenize=True, add_generation_prompt=True)), 32) for q in CASES[:8]]
trace = Executor(model, width=4, context=512, page=16).run(queue)
for key, ids in trace["tokens"].items():
    print(key, tokenizer.decode(ids, skip_special_tokens=True))
```

Use unique request keys and positive generation limits. The default executor requires each prompt plus its limit minus one to fit 512 positions. It targets the pinned full-attention Qwen2 checkpoint, one process and one GPU.

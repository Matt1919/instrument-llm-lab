# Chunked prefill and shared CUDA graph scratch

[Offline report in Chinese](index.html) · [Measurements](results/measurements.csv) · [Raw summary](results/summary.json) · [Reproduce](REPRODUCE.md) · [Plan](PLAN.md)

Three streams have generated two tokens each. A 1,720-token manual arrives. The [previous worker](../mixed/) processes all 1,723 input tokens in one pass. The new worker processes three decode tokens plus 893 manual tokens first. On the next step it advances the three streams again and finishes the remaining 827 prompt tokens.

The existing streams waited **58.87 ms** for their next token, down from **116.22 ms**. The manual itself took **118.22 ms** to produce its first token, up from **116.22 ms**. These are medians of 24 controlled arrivals for each engine.

| Measurement | Published worker | vLLM | Chunked |
|---|---:|---:|---:|
| Single 1,720-token prompt to first token, ms | 115.87 | 109.35 | 117.18 |
| Resident streams to next token, ms | 116.22 | 110.22 | 58.87 |
| Incoming manual to first token, ms | 116.22 | 110.22 | 118.22 |
| All four first tokens, one manual and three short prompts, ms | 166.22 | 153.25 | 173.07 |
| Peak HTTP allocation, MiB | 3,460.1 | 3,465.0 | 3,309.0 |
| Peak allocator reservation, MiB | 5,000 | 3,600 | 3,920 |

## What changed

- [Scheduling](layout.py) gives each decoding request one token per step. When work competes, the oldest prompt gets up to 64 tokens first and shorter remaining prompts receive space from the rest of the 896-token budget. A sole pending prompt with no active decodes can use a full graph through 2,048 tokens. Small prompt-only batches still fit the original capacities through 1,088.
- [Chunk attention](attention.py) reads an unfragmented first slice directly. Resumed slices read the per-request page table and mask future positions using the prefix length. The scheduler emits the first token only when the entire prompt has been consumed. The original split-KV decode implementation stays in place.
- [Graph capture](engine.py) uses one scratch pool for all 28 prefill capacities. Each graph owns static input and output buffers allocated outside capture. No temporary tensor is passed between graphs. A single owner serialises replays and copies results to the host before reuse. The KV store and weights remain live outside the pool. Concurrent replay of these graphs is unsupported. See [PyTorch graph memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#sharing-memory-across-captures).
- A separate process warmed the same 28 shapes with independent pools and reserved 5,730 MiB. Sharing reduced this to 3,920 MiB. The published worker used 21 shapes, so the reduction against that version is 1,080 MiB. These counters describe the PyTorch allocator. Memory held by drivers and other applications is outside the measurement.

## Client results

| Arrivals | Worker | Output tok/s | Manual first P95 | Gap P95 | Gap P99 | Finish P95 |
|---|---|---:|---:|---:|---:|---:|
| Staggered | Published | 153.19 | 138.22 | 24.53 | 117.20 | 279.50 |
| Staggered | vLLM | 145.79 | 127.31 | 36.54 | 103.69 | 305.06 |
| Staggered | Chunked | 154.91 | 176.73 | 27.44 | 60.25 | 276.80 |
| Burst | Published | 166.69 | 320.41 | 23.29 | 123.23 | 418.59 |
| Burst | vLLM | 161.81 | 314.38 | 35.80 | 120.82 | 430.66 |
| Burst | Chunked | 170.45 | 304.18 | 46.09 | 61.77 | 411.13 |

Latencies are milliseconds. Each row has 20 traces with one manual and five short requests, 120 requests overall. The manual column covers only the 20 long requests. A long stall may now occupy several shorter intervals. P99 gaps improved while the burst P95 gap increased. The staggered manual first-token P95 after subtracting admission queue time was still 170.22 ms, compared with 132.42 ms previously.

For each seed we average both rates per worker before taking their ratio. The median of the ten ratios gave +4.24% over vLLM with staggered arrivals and +5.85% with bursts (10 and 9 wins). Against the previous worker the differences were +0.66% and +1.98% (7 and 6 wins). The displayed tok/s column uses the median of all 20 rates. The small throughput differences against the previous worker warrant caution.

## Scope and checks

The reference is [8fca114](https://github.com/Matt1919/instrument-llm-lab/commit/8fca11429d78d25e660dd56062441796c86c0747). The three engines ran in separate processes in forward and reverse order on one Windows RTX 5070. The same pinned Qwen2.5-1.5B-Instruct FP16 weights, four slots, 2,048 positions, 224 MiB KV budget, token IDs, plan and client were used throughout. The Windows vLLM 0.22.1+cu132 build uses synchronous scheduling, Triton attention and decode-only graphs. Both local workers also replay prompt graphs. Greedy output stops at EOS or 12 tokens. The tests cover this desktop setup and question bank. Desktop load and GPU clocks were uncontrolled.

All 720 HTTP responses matched the reference across 8,076 output tokens. [Verification](verify.py) also checked fragmentation and irregular prefix lengths against FP32, masked cache writes, 19 reference questions, four longer trajectories, cancellation and retry after 895 tokens, and 84 ascending, shuffled and descending bucket visits. A [separate sensitivity test](SENSITIVITY.md) alternates both workers on one copy of the model to check for process-order effects.

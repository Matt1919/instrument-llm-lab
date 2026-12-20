# Mixed prompt and decode steps on one RTX 5070

[Chinese report](index.html) · [HTTP measurements](results/http.csv) · [Per-seed ratios](results/summary.json) · [Study plan](PLAN.md)

Three requests are generating when a fourth arrives. The old worker spent an entire step on the new prompt. This worker advances all four in the same Qwen2 forward. A graph can replay on different token IDs, positions and KV pages as long as the packed input fits its capacity.

## Loopback results

| Arrivals | Worker | Output tok/s | First P95 | Gap P95 | Finish P95 |
|---|---|---:|---:|---:|---:|
| Staggered | Packed split KV | 118.02 | 189.77 | 73.19 | 401.39 |
| Staggered | vLLM | 143.28 | 111.03 | 36.98 | 305.79 |
| Staggered | Mixed + graphs | 163.07 | 117.08 | 22.10 | 250.10 |
| Burst | Packed split KV | 138.88 | 413.37 | 65.15 | 512.87 |
| Burst | vLLM | 164.25 | 320.21 | 35.01 | 427.65 |
| Burst | Mixed + graphs | 185.31 | 283.09 | 20.88 | 376.26 |

Each row covers 20 traces of six requests, including one long instrument manual. Latencies are milliseconds across pooled client events. Throughput is the median of the 20 rates measured from first send to last output. Each process warmed up before timing. All 720 responses matched the reference token by token, covering 8,076 generated tokens in total.

**Paired throughput.** For each seed, average the two rates per worker, divide the new rate by the control rate, then take the median of the ten ratios. This gives +31.23% and +32.46% over the original worker, and +9.31% and +12.79% over vLLM for staggered arrivals and bursts respectively. The new worker led on all ten paired seeds in each schedule. Reversing process order gave +7.60% then +10.33% over vLLM for staggered arrivals and +11.12% then +15.56% for bursts.

**Sensitivity to run conditions.** The [earlier vLLM measurements](../versus/) were faster on this same PC. Pairing against that archive gives just +0.80% and +2.35% (7 and 9 wins). For example, vLLM took 18.29 ms for a fixed 254-token prompt then and 35.64 ms this time. The original worker also slowed down. Neither desktop load nor clocks were held fixed. The archive comparison is a sensitivity check. Only the three freshly run workers enter the main table.

## Where time went

- The worker replayed 155 of 195 prompt steps. A separate count found 155 steps containing both new and continuing requests. The two sets overlap on 119 steps. All 40 steps containing a manual took over 90 ms, and every other step took less. Long inputs still block the next output. The mixed worker had worse P99 token gaps than vLLM under both schedules.
- With a single 254-token prompt, the first token took 16.85 ms here. A 1,720-token prompt needed 106.09 ms versus 101.11 ms in vLLM. With one long and three short prompts, first token plus ten more steps took 238.74 ms versus 234.09 ms. These fixed tests used 14 runs per shape per worker. The extra six CUDA probes per shape have different graph boundaries across engines and stay out of those timings.
- The PyTorch allocator peaked at 5,000 MiB reserved here, 4,048 MiB in the original worker and 3,598 MiB in vLLM. Peak allocated memory during HTTP was about 3,460 MiB here and 3,464 MiB in vLLM. Reservation includes unused blocks. Each prompt graph currently owns a pool.

### Controlled arrival

After three streams produced two tokens each, a new prompt arrived. The table measures how long the original streams waited for their next token in milliseconds, with 12 repetitions per cell. All four modes use the same new Triton kernels. The first column disables both changes within that implementation. The unchanged packed worker in the HTTP table uses different prefill kernels.

| Arrival | Both off | Mix only | Prompt graphs only | Both on |
|---|---:|---:|---:|---:|
| None | 8.68 | 8.65 | 8.85 | 8.94 |
| 224 tokens | 64.62 | 59.35 | 26.14 | 17.65 |
| 1,720 tokens | 116.37 | 107.19 | 116.27 | 107.15 |

## Implementation

[layout.py](layout.py) packs one token per continuing request, then each new prompt. It supplies a single buffer containing token IDs, positions, cache slots, last-token indices, history lengths, page maps and tile boundaries. [attention.py](attention.py) scatters only live KV rows, computes prompt attention within each segment and reads paged history for continuing requests. The kernels assume this model's 12 query heads, two KV heads and width 128.

[engine.py](engine.py) warms 21 capacities from 64 through 1,088 tokens on an idle cache. Larger prompt batches go through the same kernels eagerly. Decode-only steps retain the original split-KV graphs. [verify.py](verify.py) checks scrambled pages and masked writes against an independent reference, then tests 19 archived questions, four longer trajectories, reordered requests, cancellation, page reuse, capture guards, boundary lengths and HTTP handling.

## Reproduce

Run from the repository root. The offline audit uses only Python's standard library. It also checks the previously recorded control configurations, environment and source digests.

```powershell
$env:PYTHONPATH = "$PWD/paged-gqa;$PWD"
python -m unittest mixed.test_layout
python -m mixed.report
```

For fresh GPU measurements use the [pinned Windows environment](../../online/README.md#reproduce-from-the-repository-root) and the [same local model snapshot](../versus/README.md). Use a new output directory and run one process at a time.

```powershell
$model = 'D:/models/Qwen2.5-1.5B-Instruct'
$out = 'work/matched-mixed'
python -m mixed.verify --model $model --output "$out/verify"
if ($LASTEXITCODE) { throw 'Verification failed' }
foreach ($case in 'local1','vllm1','mixed1','mixed2','vllm2','local2') {
    $engine = $case.Substring(0,$case.Length-1)
    $run = $case.Substring($case.Length-1)
    python -m mixed.run --model $model --engine $engine --run $run --output "$out/$case"
    if ($LASTEXITCODE) { throw "Worker failed $case" }
}
python -m mixed.report $out --write
python -m mixed.report $out
```

To check the standalone worker, run `python -m mixed.serve --model $model --port 0 --check`. For an interactive session omit `--port 0 --check` and run `python -m streaming.client --key R07` in another terminal with the same Python path.

The [shared transport](../../online/transport.py) replays token IDs with greedy generation until EOS or 12 tokens. All three workers use FP16, 4 slots, 2,048 positions per sequence, 16-token pages, a 224 MiB KV budget and no prefix reuse. The Windows community vLLM 0.22.1+cu132 build runs synchronously with Triton attention, 8,192 tokens per batch and FULL_DECODE_ONLY graphs. Only the new worker captures prefill. This tests one short-output workload on a Windows desktop. Longer generations, Linux, vLLM prefill graphs and sustained serving loads remain untested.

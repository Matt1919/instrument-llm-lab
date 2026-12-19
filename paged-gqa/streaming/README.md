# Streaming Qwen2.5 with paged attention

[Offline report](index.html) · [Decode timings](results/decode/http.csv) · [Prefill timings](results/prefill/http.csv) · [First study](PROTOCOL.md) · [Follow-up design](FOLLOWUP.md)

A four-request batch of lengths 1,711, 225, 224 and 256 contains 2,416 tokens. Padding every row to 1,711 makes the model process 6,844 positions. With the same decode backend, packing prompts and writing the KV cache directly cut the median first step from **518.95 to 153.22 ms**. The four short prompts went from 74.67 to 63.43 ms. The first step includes token selection on the host. [All 70 measurements](results/prefill/prefill.jsonl)

## End-to-end measurements

Each HTTP client asks an instrument question. One of six requests also includes a manual. Each row covers five six-request traces. The server admits at most four requests and alternates whole-prompt prefill with decode when both are ready. The controls run on the same RTX 5070 and software stack as the new code. These results use follow-up seeds 701–705.

| Arrivals | Implementation | Output tok/s | First P95, ms | Gap P95, ms | Finish P95, ms |
|---|---|---:|---:|---:|---:|
| Burst | Original service | 65.95 | 854.31 | 63.90 | 1,145.41 |
| Burst | Graph split KV | 95.84 | 624.40 | 46.07 | 743.16 |
| Burst | Packed + graph folded SDPA | 137.09 | 411.43 | 40.42 | 525.20 |
| Burst | Packed + graph one pass | 151.56 | 369.54 | 38.65 | 470.39 |
| Burst | Packed + graph split KV | **156.63** | **346.45** | 38.74 | **446.71** |
| Staggered | Original service | 74.67 | 413.06 | 70.56 | 777.70 |
| Staggered | Graph split KV | 135.34 | 155.70 | 50.17 | 347.32 |
| Staggered | Packed + graph folded SDPA | 128.07 | 143.38 | 52.91 | 366.44 |
| Staggered | Packed + graph one pass | 142.48 | **127.94** | **45.61** | **328.28** |
| Staggered | Packed + graph split KV | **144.13** | 130.51 | 45.73 | 335.98 |

Throughput is the median of five trace rates, each measured from first send to last completion. P95 uses nearest rank over the pooled client observations. Gaps exclude first tokens. Burst arrivals have zero target offset. Staggered arrivals use a nominal 16 requests/s. Admission order can differ within a burst. The [raw traces](results/prefill/http.jsonl) include actual send times and prefill groups.

- **Whole service.** The median of the five paired throughput ratios for packed split versus the original was 2.34× for burst and 1.98× for staggered arrivals. Ratios of the table medians differ from medians of paired ratios.
- **Prefill.** With graph split held fixed, packing improved throughput in five of five pairs for each schedule. The median gains were 63.1% and 5.8%. This combines removal of padding, per-sequence causal attention and avoiding a prompt cache gather.
- **Decode.** With the same packed prefill and graph replay, split KV beat page gather plus folded SDPA in all five pairs for each schedule, by a median 16.3% and 13.1%. Against one pass, split won five burst pairs but only two staggered pairs. [Paired observations](results/prefill/summary.json)
- **Memory.** The paged KV pool is 224 MiB. The packed split worker added about 345 MiB of allocated tensors after warmup, including the pool, compared with 306 MiB for packed one pass. The measured warmup took 1.60 s for packed split. These are incremental PyTorch allocations and warmup on a shared, already loaded model with local compiler caches. [Environment and warmup](results/prefill/meta.json)

## Decode in isolation

The [first experiment](results/decode/summary.json) kept prefill unchanged and shuffled seven paths within each trace. A separate fixed batch measured ten decode steps following prefill, including host metadata, page writes, all 28 layers, the vocabulary projection and greedy sampling. The table shows the median time per step over seven repetitions. The mixed batch uses a different manual from the first-step measurement above.

| Batch of four | Original | Eager split | Graph folded SDPA | Graph one pass | Graph split |
|---|---:|---:|---:|---:|---:|
| Short, ms | 32.30 | 27.05 | 9.88 | 8.60 | 8.61 |
| Mixed, ms | 33.22 | 28.85 | 13.16 | 9.89 | 8.83 |

Graph replay accounts for much of the difference from the original. The graph-matched mixed comparison gives the more specific estimate for direct page reads, **13.16 to 8.83 ms**. Graph split also lost four of five burst pairs to graph one pass before the prefill change. [Block measurements](results/decode/blocks.jsonl) · [HTTP traces](results/decode/http.jsonl)

## Implementation

1. [backend.py](backend.py) appends one position per request to the existing [page allocator](../../serving/pages.py). It uploads token IDs, positions, lengths, write slots and page IDs in one int32 buffer. The [Triton implementation](../paged_gqa.py) reads the new and past positions in place. The folded SDPA control gathers entire pages.
2. Each (batch size, context capacity) graph owns fixed addresses. Batch sizes 1–4 and capacities 256, 512 and 1,792 are warmed while the pool is empty. Other shapes use eager execution. The 1,024 and 2,048 buckets never capture over a live cache. Argmax and scheduling stay outside the graph.
3. [packed.py](packed.py) packs only fresh prompts, resets positions, runs causal SDPA separately per sequence and computes logits only at the last position of each prompt. It uses the original scheduler's admission and cancellation rules. No block-diagonal mask is materialised.
4. [serve.py](serve.py) runs one model worker on loopback. A single owner switches the Transformers attention implementation and restores it after each forward pass. Concurrent threads must not share a model across workers. The request format is `POST /generate` with JSON fields `ids` and `limit`. Each NDJSON event holds `[token_id, done, queue_ms]`. Total context is limited to 2,048 positions, output to 512 tokens.

## Check the archive without a GPU

From the repository root, PowerShell with Python 3.12 works for all commands below. On Linux set `export PYTHONPATH="$PWD"` before changing directory.

```powershell
$env:PYTHONPATH = (Get-Location).Path
Set-Location paged-gqa
python -m streaming.report --check
```

The audit checks benchmark source hashes, the trace plan, order, outputs and timings, then regenerates the two CSVs, summaries and HTML for comparison. The two studies returned all **720 HTTP responses and 8,144 output tokens** exactly as recorded in the reference. These are repeated requests drawn from a bank of 19 prompts. A matching token ID does not establish that the model read an instrument manual correctly.

## Run the service

Use a dedicated environment for [these dependencies](../requirements.txt) and a local [Qwen2.5-1.5B-Instruct snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). The loader compares the safetensors SHA-256 with the frozen trace. The measured machine used Windows, Python 3.12, Torch 2.11.0+cu130, triton-windows 3.6.0.post26 and Transformers 5.7.0. Use the `paged-gqa` requirements in place of the legacy project's Transformers 4.55 stack. The Windows build is the only stack measured here.

```powershell
# From paged-gqa with the repository root on PYTHONPATH
$model = 'D:/models/Qwen2.5-1.5B-Instruct'
python -m unittest streaming.test_streaming
python -m streaming.serve --model $model --check --port 0
python -m streaming.serve --model $model --method graph-packed-split --port 8080
# From a second terminal in paged-gqa
python -m streaming.client --key R07 --port 8080
```

The startup check compares the local HTTP responses against the archived R07 and T01 sequences. The optional [boundary test](results/boundaries.json) crosses graph and eager buckets with synthetic inputs of lengths 511, 1,023, 1,791 and 2,046 alongside three short prompts. It also checks rejection of an overlong request. A truncated chat template produced early EOS during test development, so the fixed boundary fixture inserts space tokens into an intact template. These inputs are excluded from performance timings.

## Repeat the experiments

```powershell
python -m streaming.run --model $model --output ../work/decode
python -m streaming.results ../work/decode
python -m streaming.followup --model $model --output ../work/prefill
python -m streaming.results ../work/prefill
```

Both runners require new output directories. They verify greedy decoding through EOS or 12 tokens, four longer continuations (22–40 tokens) against single-request FP16 inference and surviving requests after cancellation and page reuse. The two groups of five seeds reuse the same prompts. Results are descriptive and specific to short generations, one GPU and a local client. There is no same-stack vLLM comparison here.

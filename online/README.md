# Streaming inference on one RTX 5070

[Interactive comparison](https://matt1919.github.io/instrument-llm-lab/#online) · [中文摘要](../README.zh-CN.md#在线推理与-vllm-对照) · [Study plan](PLAN.md) · [Next experiments](../serving/ROADMAP.md)

**Whole prefill remains the local default.** Alternating prompt chunks with decode did not reliably improve P95 inter-token gaps. Under nominal 16 requests/s, the 128-token policy delivered 40.61 tokens/s vs 51.95 for whole prefill. The same HTTP harness delivered 98.71 tokens/s with a community Windows build of vLLM. All 600 requests completed, and every sequence matched the per-request native Transformers reference through EOS or 12 tokens.

## High arrival rate

Each trace issues six requests without waiting for previous replies. The second carries a long manual. Results below cover five seeds, 30 requests and 306 within-stream gaps per policy. All latency columns use pooled nearest-rank P95 in milliseconds.

| Policy | First token | Token gap | Completion | Output tokens/s |
|---|---:|---:|---:|---:|
| Fixed waves | 1,382.87 | 74.63 | 1,960.23 | 35.29 |
| Whole prefill | 775.07 | 108.53 | 1,306.55 | 51.95 |
| Chunks of 64 | 2,608.52 | 133.96 | 3,211.81 | 30.08 |
| Chunks of 128 | 1,710.05 | 134.75 | 2,365.83 | 40.61 |
| vLLM eager | 212.76 | 31.78 | 482.62 | 98.71 |

The fixed-wave admission gate protects streams that are already running but delays the first token for queued requests. vLLM beat local whole prefill on both gap P95 and throughput in all five high-rate traces. The observed gap reflects two inference stacks and their schedulers. It cannot isolate any one kernel or scheduling feature.

## Where chunking helped and where it hurt

| Nominal arrivals | Whole | 64-token | 128-token | vLLM |
|---|---:|---:|---:|---:|
| 2/s | 88.23 | 136.41 | 172.06 | 34.70 |
| 6/s | 121.36 | 127.37 | 118.96 | 37.45 |
| 16/s | 108.53 | 133.96 | 134.75 | 31.78 |
| Burst | 85.42 | 103.99 | 137.40 | 35.49 |

The table reports **P95 token gap in ms**. At 6/s the 128-token policy shaved 2.40 ms off the pooled P95 but reduced throughput from 46.82 to 36.09 tokens/s. Under a burst, 64-token chunks reduced gap **P99** from 436.27 to 131.54 ms while worsening P95 and lowering throughput from 51.41 to 28.66 tokens/s. Treat that P99 as exploratory. Only a few events determine it.

Our [scheduler](engine.py) alternates prefill and decode in separate forwards while both are pending. The chunk size is per prompt. It uses the previous 16-token page store, gathers dense keys and values, applies a per-row causal mask and synchronizes greedy outputs even for incomplete chunks. These operations are candidates for profiling. Their individual costs have not yet been isolated. An empty slot can admit another stream between steps. The fixed-wave policy admits only while idle.

## Measurement boundaries

- Real HTTP over loopback with synthetic send times. Each [trace](design.py) sends five single-card prompts (223–273 tokens) and one long input (1,711–1,721 tokens). Seeds 211–215 select from the original test split. There are 19 distinct tokenized inputs. Repeated requests are not independent new questions.
- Four policies run in shuffled order within each trace. The community vLLM run follows in a separate process on the same GPU. Both engines warm up before measurements and reuse exactly the same [HTTP server, NDJSON events and client](transport.py). Each stream uses one connection. Client timestamps include HTTP, queueing and host receipt. Prompt tokenization and model loading are excluded. The queue clock measures enqueue to admission in the wrapper, not vLLM's internal queue.
- Time to first token and completion start at actual client send. A gap is the interval between client reads of successive tokens in the same stream. Throughput divides output tokens by the interval from first send to last token, including idle time. The displayed rate is the median of five per-trace rates. Percentiles pool successful requests or events. Incomplete traces are excluded from rate summaries and errors are preserved. Maximum recorded dispatch lag was 2.44 ms.
- Short traces measure response to arrivals. They cannot establish sustainable capacity, production latency or answer quality. At 2/s, idle time dominates the throughput denominator. At 16/s requests arrive only for roughly one third of a second. P99 completion on 30 requests is the maximum.
- [Local raw events](http.jsonl) · [vLLM raw events](vllm.jsonl) · [P50/P95/P99, errors and per-seed summaries](../results/online.json). The checker validates source hashes, trace order, deadlines, first-to-last timestamps, tokens and the common model identity.

## Same GPU, different software

| Setting | Local engine | vLLM |
|---|---|---|
| Model | Qwen2.5-1.5B-Instruct FP16 | Same weight, tokenizer and template hashes |
| Request limits | 4 active, 2,048 positions each | Same limits |
| Generation | Greedy, EOS or 12 tokens | Same token IDs, stops and cap |
| Software | Python 3.11.15, Torch 2.11.0+cu128, Transformers 4.55.4 | Python 3.12.14, Torch 2.11.0+cu130, Transformers 5.7.0 |
| Execution | Eager SDPA, 224 MiB page store | vLLM 0.22.1+cu132, eager Triton attention, 256 MiB KV budget |
| Prompt handling | Whole or bounded chunks per request | Native scheduler, chunking enabled with a total 2,048-token budget |

No cross-request prefix reuse. vLLM uses a synchronous in-process engine, no CUDA graphs and no asynchronous scheduling. The engine may process a long input in one step within its budget. This comparison measures the recorded configurations, not optimized Linux vLLM or its standard OpenAI API server. The vLLM result uses the [SystemPanic Windows release](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.22.1), a community port. See [upstream platform support](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/).

## Reproduce from the repository root

The archive checker uses the standard library. For GPU execution, use the [existing local environment](../README.md#reproduce) and pinned checkpoint. The benchmark binds only to 127.0.0.1. Choose a new destination for each run.

```bash
python -m online.check
python -m unittest test_online
python -m online.bench models/target work/online/http.jsonl
python -m online.check --input work/online
python -m online.server models/target --policy c128 --port 8791
```

The optional server accepts a POST to `/generate` with a JSON object such as `{"ids":[9707,11,1879],"limit":8}`. It streams one JSON array per line containing token ID, finish flag and admission wait in milliseconds. Stop the foreground server before running another GPU benchmark.

For the Windows comparison create a separate Python 3.12 environment. The measured setup used the [package snapshot](windows-packages.txt) for this eager path and the wheel pinned below. Install the CUDA Torch wheels from PyTorch's index first. The snapshot omits optional components of the community wheel that the measured path does not use.

```powershell
python -m pip install --no-deps torch==2.11.0+cu130 torchvision==0.26.0+cu130 torchaudio==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install --no-deps -r online/windows-packages.txt
python -m pip install --no-deps "https://github.com/SystemPanic/vllm-windows/releases/download/v0.22.1/vllm-0.22.1%2Bcu132-cp312-cp312-win_amd64.whl#sha256=e032531b2eaf53522f050590ae03d92116a4fc09cbe15e3b2d6c5671e6d2ad24"
python -m online.compare models/target work/online/vllm.jsonl --source work/online/http.jsonl
python -m online.check --input work/online
```

The raw header records the exact engine flags. Use the same hardware and checkpoint for both stages. The portable command `python -m online.check --write` rebuilds the published demo from the committed archives only.

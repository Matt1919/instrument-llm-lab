# Qwen2.5 on one RTX 5070 · matched vLLM comparison

[Offline report in Chinese](index.html) · [HTTP results](results/http.csv) · [Study plan](PLAN.md) · [Arrival experiment](DIAGNOSTIC.md)

Both engines returned all 5,384 expected output IDs across 480 loopback HTTP requests. With a stable group of four requests, one long and three short, a decode step took 8.70 ms here and 8.28 ms in vLLM. Introducing a new short prompt while three other sequences were generating exposed a much larger difference. The existing streams waited **38.00 ms here and 19.92 ms in vLLM** for their next output.

## HTTP results

| Arrivals | Worker | Output tok/s | First P95 | Gap P50 | Gap P95 | Finish P95 |
|---|---|---:|---:|---:|---:|---:|
| Burst | Packed split KV | 155.60 | 356.30 | 8.86 | 40.62 | 453.27 |
| Burst | vLLM | 175.63 | 298.30 | 8.87 | 22.81 | 397.62 |
| Staggered | Packed split KV | 140.94 | 128.26 | 8.82 | 49.20 | 337.77 |
| Staggered | vLLM | 160.05 | 113.47 | 8.82 | 23.68 | 258.64 |

Latencies are milliseconds measured by the same [client](../../online/transport.py). Each row covers 20 traces of six requests with one long manual. Burst offsets are zero. Staggered arrivals use 16 requests/s with jitter. Throughput is the median of 20 trace rates from actual first send to last response. Percentiles use nearest ranks of pooled client events. Queueing measures time until admission to one of four slots.

**Paired analysis.** Average the two rates for each seed and worker, divide local by vLLM, then take the median of the ten ratios. Local throughput reached 87.51% of vLLM in bursts and 91.12% with staggered arrivals. vLLM led on all ten seeds under each schedule. These ratios differ from dividing the displayed medians. Both engines were faster on the second pass. See [per-pass rates and paired ratios](results/summary.json). Repeated seeds and prompts limit the generality of these numbers.

## Where the delay appears

- **New arrivals.** Start three short requests, generate two tokens each and inject a fourth. With no arrival, the next step took 8.57 ms locally and 8.56 ms in vLLM. With a 224-token arrival, the local worker completed its prefill first, then resumed decoding. vLLM returned new and existing tokens in one step in all 12 repetitions. With a 1,720-token manual the waits were 122.89 and 102.73 ms. In the HTTP runs vLLM emitted first and continuation tokens together on 157 steps. The local scheduler did so on none. Different model implementations also contribute to this comparison.
- **Short prefill.** A fixed 254-token input took 26.79 ms to first token locally and 18.29 ms in vLLM. In a separate local-only experiment, graph replay reduced the same fixed-address forward from 26.08 to 16.52 ms. This excludes changing token IDs, slot writes to different addresses, scheduler overhead and sampling. The 1,720-token forward changed from 113.33 to 110.23 ms. Test dynamic inputs next, including repeated page reuse and mixed batch lengths.
- **Steady decode.** The local worker took 7.46 ms per step on one short request versus 7.72 ms for vLLM. For four short requests the figures were 8.50 and 8.25 ms. Each sample averages ten steps after first token, with 14 samples per shape. CUDA events cover different graph boundaries. The local graph includes the vocabulary projection and this vLLM build computes logits after graph replay. Use whole-step wall time to compare engines.
- **Tail behaviour.** Out of 2,452 gaps per engine, 302 exceeded 25 ms locally versus 82 in vLLM. At 100 ms the counts were 45 and 41. Both thresholds are exploratory. See [diagnostics](results/diagnostics.json).

## Controls and scope

Windows 11, RTX 5070, driver 621.24, Python 3.12.14, PyTorch 2.11.0+cu130, Transformers 5.7.0, triton-windows 3.6.0.post26 and the [Windows community vLLM wheel](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.22.1) 0.22.1+cu132. The wheel build tag differs from Torch's. Both workers use the same installed Python environment. Their internal kernels and graph boundaries differ.

- The local implementation is [0884f52](https://github.com/Matt1919/instrument-llm-lab/commit/0884f5211b71b2be84ffa9ea9610d11fc6ebf0f7). Both use the same FP16 weights and token IDs, 16-token pages, 224 MiB of KV storage, four concurrent requests, a 2,048-token context per request and no cross-request prefix reuse. Model and tokenizer digests are verified before each run.
- vLLM uses the synchronous in-process engine and Triton attention, FULL_DECODE_ONLY graphs for sizes 1–4, no Inductor and a total token budget of 8,192. This allows all four prompts to fit at once. Both workers use eager prefill and decode graphs. The per-step instrumentation counts actual PyTorch graph calls. Warmup and startup are excluded. The older eager vLLM results are excluded too.
- These numbers cover the same short greedy decoding workload, with EOS or a 12-token cap. Inputs reuse the instrument question bank. They do not establish long-output throughput, sustainable load, Linux performance or the speed of vLLM's OpenAI server.

## Reproduce

Use the repository root as the working directory throughout. Only the standard library is needed to check the archive. Use Python 3.12 and the [pinned Windows environment](../../online/README.md#reproduce-from-the-repository-root) for new GPU runs. Follow the Windows wheel paragraph there and use the same environment for both workers. Start with a local [model snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). Run the commands serially. Use a fresh output directory each time.

```powershell
$env:PYTHONPATH = "$PWD/paged-gqa;$PWD"
python -m versus.report

$model = 'D:/models/Qwen2.5-1.5B-Instruct'
$out = 'work/paired'
python -m versus.runner --model $model --output "$out/local1" --engine local --run 1
python -m versus.runner --model $model --output "$out/vllm1" --engine vllm --run 1
python -m versus.runner --model $model --output "$out/vllm2" --engine vllm --run 2
python -m versus.runner --model $model --output "$out/local2" --engine local --run 2
python -m versus.analysis $out --write
python -m versus.diagnose --model $model --engine local --output "$out/local-diag"
python -m versus.diagnose --model $model --engine vllm --output "$out/vllm-diag"
```

[runner.py](runner.py) records HTTP, fixed-batch and CUDA timing samples. [analysis.py](analysis.py) reconstructs trace assignments, metrics and paired ratios. [diagnose.py](diagnose.py) runs the controlled injections and repeated prefill. [evidence.py](evidence.py) checks the diagnostic matrices. The HTML report and its narrative describe the archived data only.

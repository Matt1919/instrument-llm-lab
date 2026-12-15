# Reusing the instrument manual across questions

**Reusing 1,692 tokens cut median model-side time to first token by 77.4% in a mask-controlled test** on one RTX 5070. The more striking default comparison (87.4%) includes an attention-mask effect. This is a standalone prefill experiment. The live answer server and its decoding paths are unchanged.

[Interactive comparison](https://matt1919.github.io/instrument-llm-lab/#prefix) · [中文](../README.zh-CN.md#共享手册的前缀缓存) · [Plan](PLAN.md) · [Recomputed data](../results/prefix.json)

## The diagnostic that changed the interpretation

Our [pilot](pilot.json) compared full prefill with an already prepared prefix. The median dropped from 229.21 to 28.28 ms across 120 pairs. The first greedy token matched every time. In the planned [sweep](sweep.json) even a 256-token prefix saved over 100 ms. In a fresh process with a different seed, the exploratory [short-prefix run](short.json) found the same abrupt change with **just one token** (226.60 to 125.27 ms). That prompted a further control.

In the [mask control](control.json) we interleaved two zero-cache conditions and three warm conditions within the same question and round. Transformers 4.55.4 can omit the explicit mask on the full sequence and ask SDPA to enforce causality. The [control script](control.py) forces mask construction only in the second full-prefill condition. It records the helper decision on every timed call and aborts if a cached call skips the mask. All conditions preserve causal attention.

| Condition | Cached tokens | Median TTFT (ms) | Paired ms saved vs explicit full (95% interval) |
|---|---:|---:|---:|
| Default full prefill | 0 | 229.23 | −102.84 [−105.30, −100.62] |
| Explicit causal mask | 0 | 124.96 | reference |
| Explicit causal mask | 1 | 126.44 | −0.33 [−1.10, 0.24] |
| Explicit causal mask | 256 | 107.45 | 17.06 [16.64, 18.41] |
| Explicit causal mask | 1,692 | 28.26 | 97.64 [96.14, 98.30] |

A single cached token provided no clear benefit once the mask policy matched. A long prefix still helped. All 72 first tokens per condition matched the explicit full baseline. The comparison identifies sensitivity to mask handling on this stack. It does not identify a particular CUDA kernel. A [subsequent four-arm profiler study](../serving/README.md#attention-dispatch) found that the mask helper also changed KV head expansion. With the mask held implicit, expanding KV heads switched the observed backend from math to efficient attention. The second GPU remains an open replication.

## Planned sweep with the default full baseline

| Cached tokens | Median TTFT (ms) | Paired ms saved (95% interval) | Median setup (ms) | Logical KV (MiB) |
|---:|---:|---:|---:|---:|
| 0 | 223.81 | — | — | — |
| 256 | 106.13 | 117.75 [115.97, 119.90] | 36.59 | 7.00 |
| 848 | 68.80 | 155.04 [152.47, 157.14] | 78.29 | 23.19 |
| 1,280 | 40.25 | 183.49 [182.13, 185.64] | 139.72 | 35.00 |
| 1,692 | 28.27 | 194.26 [193.47, 197.37] | 216.13 | 46.27 |

The final 412 cached tokens cost about 11.27 MiB of logical key/value storage for a further 11.98 ms reduction in pooled median latency. The demo's break-even estimate divides the median of five setup times by the paired saving against the default baseline, rounding up. It assumes a dedicated setup followed by identical hits. Cache eviction, contention and hit probability are outside this experiment.

## Measurement and interpretation

- Qwen2.5-1.5B-Instruct, FP16, SDPA, batch 1, Python 3.11.15, PyTorch 2.11.0+cu128, Transformers 4.55.4. The runner checks the target weights against the earlier archive. The two sweeps record a digest of the tokenized prompts.
- The reference concatenates deduplicated evidence strings from the 36 original rows. No answer fields are inserted. Every arm receives the same full prompt for a question (1,711–1,731 tokens). Only the number of leading tokens already in the cache changes. The largest prefix covers about 98% of the input.
- Each new run warms up on five questions, then shuffles 24 questions and condition order in each of three rounds. Each condition has 72 timings. The pilot used five rounds and is reported separately. Seeds are 42 for the main sweep, 1337 for the short run and 2026 for the control.
- Timing starts with inputs already on the GPU and ends after greedy selection and synchronization to the host. It excludes tokenization, queueing, transport, prefix preparation and cache trimming. All warm caches coexist. Logical payload is 28,672 bytes per token (28 layers × K and V × 2 KV heads × 128 dimensions × 2 bytes). This is not a GPU peak-memory measurement.
- For each question take the median of three within-round differences. Report the median across questions and resample whole questions 10,000 times (seed 42, 2.5th and 97.5th percentiles). This describes question mix in this run. Percentages use pooled medians, so subtracting the table medians need not reproduce paired savings.
- In each sweep all first tokens matched full prefill. On eight additional questions drawn from the same source material, every cached sequence matched through 16 greedy tokens or EOS. The mask control checked only the first token. These checks do not score correctness or establish parity beyond the tested output lengths.

## Run from the repository root

CPU verification recomputes the published summary and checks the paired schedule, hashes, mask decisions and output differences.

```bash
python prefix/check.py
python -m unittest test_prefix
```

For new GPU runs, follow the [environment setup](../README.md#reproduce) through `python prepare_models.py models`. Each command writes a new file and refuses to overwrite it. Keep the repository's LF line endings for script hashes.

```bash
python prefix/bench.py models/target work/sweep.json
python prefix/short.py models/target work/short.json
python prefix/control.py models/target work/control.json
python prefix/check.py --input work/sweep.json
python prefix/check.py --input work/short.json
python prefix/check.py --input work/control.json
```

The frozen [pilot runner](pilot.py) writes `results.json` in the current directory. To replay it, create a fresh `work/pilot` directory, change into it and run `python ../../prefix/pilot.py ../../models/target ../../data/cases.jsonl`. The original filename in its header predates the move. Use `python prefix/check.py --write` from the repository root only to regenerate the published summary from the archived runs.

# Instrument LLM Lab experiments

[Interactive results](https://matt1919.github.io/instrument-llm-lab/) · [Setup](README.md#reproduce) · [中文概览](README.zh-CN.md) · [Error analysis](results/error-notes.md)

I wanted to know why a draft model could guess most tokens correctly and still slow down inference. The first study measured target precision and a four-token draft. The follow-up profiled that decoder, changed one component at a time and introduced two controls for CUDA Graphs. Compare rows **within a run**. The scheduling, GPU load and memory residency changed between studies.

## 1. Original four configurations

[Raw requests](results/runs/) · [Summary](results/summary.json) · [Prompt development](results/development/) · [Note review](results/note-review.md)

Each configuration ran in a fresh process on an RTX 5070. One warm-up preceded two seeded passes at batch size one with empty KV caches and a 128-token limit. The target was Qwen2.5-1.5B-Instruct, either FP16 or bitsandbytes NF4. The optional FP16 Qwen2.5-0.5B-Instruct proposed up to four tokens per round (K=4).

The [greedy verifier](engine.py) accepts the longest matching prefix. A mismatch emits the target's correction and discards the remaining guesses. A complete match can emit one additional target token. The implementation tracks both KV caches so a rejected suffix cannot affect later tokens. This is a greedy implementation inspired by [Leviathan, Kalman and Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html).

- With the FP16 target, the draft reached 72.6% acceptance. Throughput fell from 23.5 to 18.5 output tokens/s.
- Quantizing the target under standard decoding reduced PyTorch peak allocation from 2.91 to 1.19 GiB and the first-pass score from 22/24 to 19/24. See [R11](https://matt1919.github.io/instrument-llm-lab/?case=R11&mode=nf4-solo#cases) for a changed range limit.
- All 144 matched requests agreed on output token IDs and the stop condition at the same target precision, across 36 questions, two passes and two precisions. Peak allocation includes resident weights and caches for that configuration.

The first pass supplies accuracy. A record edit requires an accompanying Chinese sentence, but the automatic scorer can only check its presence. A separate single-reviewer, Codex-assisted retrospective check covers all ten frozen edits. See [T03](https://matt1919.github.io/instrument-llm-lab/?case=T03&mode=nf4-solo#cases) for a correct numeric record paired with incorrect prose.

## 2. Development experiments

These measurements used the 12 development questions. V1 collected phase wall times and CUDA events. V2 and V3 used two passes without the phase timers.

| Stage | Variable and observation | Decision |
|---|---|---|
| [V1](experiments/profile/v1/requests.jsonl) | Standard target steps took 14.01 s in total. Block verification took 4.02 s, draft work took 13.88 s, and explicit cache cropping took 0.022 s. | Draft work alone exceeded the 9.99 s saved. Try fewer guesses. |
| [V2](experiments/profile/v2/requests.jsonl) | K=1, 2, 4 and 8 gave 22.59, 21.03, 19.28 and 16.48 tokens/s. Standard decoding gave 22.76. | Use K=1 as the strongest draft control. |
| [V3](experiments/profile/v3/requests.jsonl) | Reading the draft IDs back once per block at K=4 gave 17.68 tokens/s against 19.02 for the original K=4. It generated 54 surplus guesses past end tokens. | Keep the original readback. |

The V1 draft phases accounted for 74.2% of measured speculative wall time. Timers include synchronization effects. The explicit crop phase covers only cache truncation, and does not measure all memory traffic. In the V3 files `v4` means the V3 candidate with a window of four. The later adaptive V4 is a separate experiment.

## 3. Eight-way paired study

[Original run](experiments/runs/paired/) · [Low-load retest](experiments/runs/retest/) · [Environment and file hashes](experiments/runs/retest/env.json) · [Setup cost](experiments/runs/retest/setup.json)

Both runs used the same model hashes, FP16 target, greedy decode, SDPA, batch size one, 128-token cap and seeded order. After warm-up and two smoke cases, each question ran through all eight configurations in a seeded order. The second pass reversed that order per question. Each run contains 384 original requests and 128 follow-up requests, giving **1,024 timed requests** across the two runs. Each configuration kept its weights resident. Use the first study for per-configuration memory comparisons.

| Configuration | What changed | Tokens/s | P95 ms | Accepted |
|---|---|---:|---:|---:|
| `solo` | Standard FP16, dynamic cache | 34.71 | 1,560 | — |
| `v2` | Add the FP16 draft, K=1 | 34.57 | 1,662 | 88.00% |
| `v4` | Raise K to 2 after two fully accepted blocks, reset after rejection | 33.37 | 1,769 | 85.09% |
| `v5` | Quantize the draft only, 168 NF4 linear layers | 26.25 | 2,152 | 87.31% |
| `v6` | Retain the first and last eight draft layers out of 24, no retraining | 27.63 | 2,050 | 30.77% |
| `fixed` | Use fixed KV buffers with K=1, graph replay disabled | 36.47 | 1,617 | 87.75% |
| `v7` | Enable graph replay on the fixed path | 101.29 | 538 | 87.75% |
| `solo_graph` | Run the target alone with the same graph machinery | 98.97 | 544 | — |

Figures above use the original 24 questions in the low-load retest. V4, V5 and V6 each branch from V2. A smaller draft footprint in V5 did not make decoding faster. V6 also lost most of the accepted guesses. The [fixed buffers](experiments/replay.py) hold 512 positions. Prefill uses the usual model call. During decoding, one- and two-token steps use fixed addresses, a moving cursor and a causal mask that hides rejected or stale positions.

**Which part helped?** V7 / fixed measures graph replay with the same cache layout. The ratio was 2.78× and all 48 requests finished sooner. V7 / V2 was 2.93× but also changed cache layout. V7 / solo_graph tests the extra draft model after accelerating both decoders. Median first write rose from 34.1 to 70.4 ms with the draft.

| GPU use at start | Questions | Standard + graphs | V7 | Relative throughput, 95% interval | Faster requests |
|---|---|---:|---:|---:|---:|
| 2% | Original 24 | 98.97 | 101.29 | +2.35% [−1.45, +5.12] | 29/48 |
| 2% | Additional 8 | 98.29 | 104.92 | +6.74% [+0.36, +11.64] | 13/16 |
| 88% | Original 24 | 16.99 | 19.09 | +12.39% [+5.91, +17.98] | 34/48 |
| 88% | Additional 8 | 24.18 | 22.37 | −7.47% [−14.73, −0.41] | 4/16 |

Rates are output tokens/s. GPU utilization was a snapshot before loading. Background activity was uncontrolled, so these two batches cannot establish the effect of GPU load. The small sample and the changing direction of the draft effect limit any claim about other workloads.

### What the metrics mean

- **Throughput** divides the total number of final output tokens by total request seconds. Timing starts before prompt formatting and tokenization, includes prefill and decode, and ends after a GPU synchronization. Loading, graph preparation (12.15 s in the retest), final text conversion and HTTP transport are outside the timer.
- **First write** measures the first emission inside the decoder. The demo sends a complete response. P95 is the nearest-rank 95th percentile of request times.
- **Acceptance** counts accepted draft tokens divided by proposed draft tokens. Bonus and correction tokens are excluded from the numerator.
- **Intervals** come from 3,000 paired bootstrap samples of questions with both passes kept together. They cover variability across these questions. They cannot account for all system noise.
- **Parity** compares generated IDs and the stop condition with standard decoding. All 448 comparisons per batch matched. The same 512 requests also matched across runs, including draft block histories. The 24 original questions scored 22/24, while the 8 [follow-ups](experiments/data/fresh.jsonl) scored 4/8 on each pass. The follow-ups reuse evidence and include two wrong values and two type errors. See [the failed cases](results/error-notes.md#additional-questions).

## 4. Reproduce or audit

Run everything from the repository root with Python 3.11. Keep assertions enabled. The archive checks need no third-party packages.

```bash
python verify_archive.py
python experiments/export.py
python serve.py --open
```

The [exporter](experiments/export.py) verifies file hashes, recomputes scores, paired statistics and output parity, then checks [the page data](results/paired.json). Add `--write` to rebuild that file. The pinned input copies under `experiments/` preserve the script and data hashes in the saved runs. Keep their original line endings.

For a fresh benchmark, install the [CUDA environment and models](README.md#reproduce) first. Use a fresh output path for each invocation. The recorded driver was 621.24 and the torch build was 2.11.0+cu128. An NVIDIA GPU and `nvidia-smi` are required for the GPU scripts.

```bash
python -m unittest -v test_lab
python run_suite.py --models models --output work/runs
python report.py --raw work/runs --out work/report
python experiments/profile/run.py v1 --models models --output work/v1
python experiments/profile/run.py v2 --models models --output work/v2
python experiments/profile/run.py v3 --window 4 --models models --output work/v3
python experiments/probe.py models
python experiments/bench.py --models models --output work/speed --restart-on-release
python experiments/analyse.py work/speed
```

The optional `--restart-on-release` guard preserves partial results and exits with code 23 if free GPU memory increases by more than 3,000 MiB over the lowest observed value. Start again in a new directory if that happens. For a short validation, use `--smoke-only` with `bench.py` and skip analysis. The two archive batches remain unchanged.

### Separate NF4 layer audit

Download the K_MAN PDF from the [source list](data/source-urls.json). The [audit](quant_audit.py) checks its digest before extracting up to 96 tokens from each of PDF pages 503–534. It selects channel scales on those 32 passages and uses 12 development prompts to measure layer-output error. The reference packer matched bitsandbytes on three sampled weight slices. The observed 18–29% error reduction applies only to those Q-projection slices. The deployed NF4 model used standard bitsandbytes weights.

```bash
python quant_audit.py --models models --manual manuals/truevolt.pdf --output work/quant-audit.json
python inspect_parity.py --models models --raw work/runs --out work/parity-probes.json
```

[Layer results](results/quant-audit.json) · [Source revisions and scoring](data/README.md) · [Original evaluation code](tasks.py)

## 5. Shared manual and prefix KV reuse

[Study, code and archived trials](prefix/README.md) · [Interactive results](https://matt1919.github.io/instrument-llm-lab/#prefix)

The longer shared-manual prompt and model-side clock differ from the answer replay above. Do not combine their latency figures. A pilot and [planned sweep](prefix/PLAN.md) led to two exploratory checks. Reusing just one token appeared to cut latency substantially. Interleaving two uncached conditions showed that changing the causal-mask policy alone could reproduce the jump. Under a matched explicit mask policy, long-prefix reuse reduced median model-side time to first token by 77.4% (124.96 to 28.26 ms). Run `python prefix/check.py` to verify all four archives.

## 6. Dispatch, scheduling and KV storage

[Protocol and measured results](serving/README.md) · [Raw operator and CUDA aggregates](serving/dispatch.json) · [Burst traces](serving/burst.json) · [Pool allocations](serving/capacity.json) · [Next experiments](serving/ROADMAP.md)

The four-way profile separates KV head expansion from causal masking on the earlier long prompts. A second benchmark uses short instrument questions and includes queue time from a synchronized burst. Its timing metrics cannot be compared directly with the long-prompt study. A final test sizes the KV pool offline. Run `python serving/check.py` to reproduce the browser data and validate the scheduling traces.

## 7. Open-loop streaming and chunked prefill

[Report and protocol](online/README.md) · [Local engine](online/http.jsonl) · [vLLM replay](online/vllm.jsonl) · [Interactive distributions](https://matt1919.github.io/instrument-llm-lab/#online)

The client scheduled arrivals independently of earlier responses. Across five seeds, four arrival patterns and five policies, all 600 HTTP streams matched the native oracle up to EOS or 12 generated tokens. The primary P95 gap did not consistently improve with 64 or 128 token chunks. The local default remains whole prefill. Run python -m online.check to recompute the measurements.

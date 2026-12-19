# Instrument LLM Lab

**[Streaming Qwen2.5 with paged attention](paged-gqa/streaming/)** · [Client timings](paged-gqa/streaming/results/prefill/http.csv) · [Reproducible report](paged-gqa/streaming/index.html)

On one RTX 5070, the service returned the reference token IDs for 720 HTTP requests. Packing prompts and replaying paged decode lowered burst P95 time to first token from 854 to 346 ms against the original service. The study separates the effect of graph replay from the attention implementation.

[Paged GQA kernel](paged-gqa/) · [Interactive demo](https://matt1919.github.io/instrument-llm-lab/) · [中文版](README.zh-CN.md) · [Experiment log](EXPERIMENTS.md) · [Questions and sources](data/README.md)

A technician switches a multimeter to the 2 A range. Does the frequency counter still work up to 10 kHz? The HMC8012 table says **5 kHz**. In [case R11](https://matt1919.github.io/instrument-llm-lab/?case=R11&mode=nf4-solo#cases), a 4-bit model copied the limit from the adjoining range. Its JSON looked perfectly usable.

I tested inference on a desktop RTX 5070. How much memory can a smaller representation save before an answer changes? When does a second model actually make a request finish sooner? How much time can we save by reusing a manual across questions?

[![Interactive benchmark showing standard and speculative decoding on the RTX 5070](figures/demo.png)](https://matt1919.github.io/instrument-llm-lab/)

## Explore the measurements

The [public demo](https://matt1919.github.io/instrument-llm-lab/) replays saved GPU responses. Pick a question, follow its page reference to the manufacturer's PDF, then compare the expected fields, raw answer and timings across configurations. The language switch changes the interface and question. The measured input was a Chinese request with English evidence, and the recorded answer stays in its original language.

- [Compare decoding speed](https://matt1919.github.io/instrument-llm-lab/#results) on the original 24 questions and 8 follow-ups. Switch between both runs to see the variability.
- [Inspect a wrong unit](https://matt1919.github.io/instrument-llm-lab/?case=T03&mode=nf4-solo#cases). The numeric fields passed, but the note turned days into hours. [Review method and all ten verdicts](results/note-review.md).
- [Inspect a shared error](https://matt1919.github.io/instrument-llm-lab/?case=F06&mode=v7#cases). All eight speed configurations reproduced the same wrong answer.

The 44 examples include 12 development questions. Each provides the relevant facts from a Keysight, HIOKI or Rohde & Schwarz document. The test covers reading supplied evidence and producing typed JSON. It does not measure PDF retrieval, OCR or instrument control.

## Paged attention during decode

On a four-request batch with one long manual, reading the page table directly took 58.9 µs per layer in eager mode. Gathering the pages and folding the query heads into PyTorch SDPA took 239.6 µs. Splitting the work helped during CUDA Graph replay and cost time in eager mode.

[Kernel and tests](paged-gqa/) · [Latency by batch and context](https://matt1919.github.io/instrument-llm-lab/paged-gqa/) · [Earlier profiling and grammar experiments](diagnostics/)

## Streaming requests and vLLM

[Explore the latency distributions](https://matt1919.github.io/instrument-llm-lab/#online) · [Report and raw events](online/README.md) · [Next experiments](serving/ROADMAP.md)

I replayed **600 streaming HTTP requests** on one RTX 5070. A long manual arrived second in each six-request trace. Every generated sequence matched the native per-request reference through EOS or the 12-token cap.

At a nominal 16 arrivals/s, whole prefill delivered **51.95 tokens/s** vs **40.61** for 128-token chunks and **98.71** for eager vLLM. P95 token gaps were 108.53, 134.75 and 31.78 ms respectively. Whole prefill remains the local default. The same loopback client used synthetic arrival times with identical token IDs. vLLM ran in a separate Windows community build with different CUDA libraries and attention kernels. These are short traces, not sustained production rates.

## Serving a burst of requests

[Interactive scheduler comparison](https://matt1919.github.io/instrument-llm-lab/#serving) · [Runtime and GPU measurements](serving/README.md) · [Next experiments](serving/ROADMAP.md)

With 24 requests arriving together and mixed output caps, continuously refilling four slots raised throughput from **68.91 to 107.44 tokens/s** over fixed waves. P95 completion fell from **4.26 to 2.71 seconds**. All 384 capped sequences across both workloads, four policies and three rounds matched native greedy decoding. When every request took 12 tokens, the two schedulers produced the same sequence of batches.

A separate allocation test reduced the mixed workload's KV pool from 56 to 32 MiB with either tight fixed slots or 16-token pages. Paging added value when the lengths were highly skewed. [Inspect the synthetic control](serving/README.md#separate-allocation-test).

## What changed the speed?

The first FP16 implementation proposed up to four tokens at a time. The target accepted **72.6%**, yet throughput fell from **23.5 to 18.5 tokens/s**. [Profiling on 12 development questions](experiments/profile/v1/requests.jsonl) showed why. Verification saved about 10 seconds of target work, while the draft model took 13.88 seconds. Explicit cache cropping took about 22 milliseconds.

I shortened the draft window, tested smaller drafts, then added fixed KV buffers and CUDA Graphs. The last experiment also ran standard decoding with graphs to isolate the value of the draft model.

| FP16 target, low-load start | Output tokens/s | Median first write | P95 request | Draft accepted |
|---|---:|---:|---:|---:|
| Standard | 34.71 | 33.3 ms | 1,560 ms | — |
| One-token draft (V2) | 34.57 | 91.2 ms | 1,662 ms | 88.00% |
| One-token draft, fixed cache | 36.47 | 85.4 ms | 1,617 ms | 87.75% |
| Standard + CUDA Graphs | 98.97 | 34.1 ms | 544 ms | — |
| One-token draft + CUDA Graphs (V7) | **101.29** | 70.4 ms | **538 ms** | 87.75% |

These rows use the same [24 questions, two passes, batch size one](experiments/runs/retest/summary.json). Graph replay raised speculative throughput **2.78×** with the cache layout held fixed. With graphs on both sides, adding a draft gave **+2.35%** (paired 95% bootstrap interval **−1.45% to +5.12%**). It won 29 of 48 requests and took longer to emit the first token. For interactive use on this machine I would start with standard decoding and graphs. The simple FP16 path remains the default for longer prompts and a quicker start.

All eight configurations returned identical token IDs and stop conditions for the same request. They passed **22/24** original questions and **4/8** follow-ups per pass. The extra eight reuse source material, so they are a small stress test. The [experiment log](EXPERIMENTS.md) includes the other configurations, both GPU load snapshots and the timing boundaries.

## Caching a shared manual

[Compare prefix lengths](https://matt1919.github.io/instrument-llm-lab/#prefix) · [Protocol, code and raw measurements](prefix/README.md)

Reusing one token appeared to save about 100 ms. That was the clue to retest the baseline. With **no cache**, changing how SDPA received the causal mask reduced median time to first token from 229.23 to 124.96 ms. With the same explicit mask policy, caching one token took 126.44 ms.

Reusing **1,692 tokens** still reduced median model-side latency from **124.96 to 28.26 ms (77.4%)**. Across 24 questions and three randomized rounds, the median paired saving was 97.64 ms (95% question bootstrap interval 96.14–98.30 ms). All 72 first tokens matched. This is a warm hit with ~98% of the prompt shared, batch one on an RTX 5070. Setup, tokenization and network time are excluded.

[Profiler follow-up](serving/README.md#attention-dispatch) found a confound. Changing the mask also changed how Transformers passed KV heads to SDPA. With implicit masking held fixed, expanding KV heads switched the observed backend from math to efficient attention and reduced the median from 232.53 to 110.92 ms on eight long-manual prompts.

## What did 4-bit weights cost?

In the separate [four-configuration study](https://matt1919.github.io/instrument-llm-lab/?view=quant#results), quantizing the **target** to NF4 reduced peak allocated memory from **2.91 to 1.19 GiB** with standard decoding. The score fell from **22/24 to 19/24**, and throughput fell from **23.5 to 17.1 tokens/s**. These runs used separate processes and a different schedule from the speed study.

![Original four configurations measured for latency, allocated memory and structured answers](figures/benchmark.png)

## Reproduce

Use Python 3.11. Replay and archive checks use only the standard library. Run commands from the repository root.

```bash
git clone https://github.com/Matt1919/instrument-llm-lab.git
cd instrument-llm-lab
python verify_archive.py
python experiments/export.py
python prefix/check.py
python serving/check.py
python -m online.check
python serve.py --open
```

For a **new question**, stop the replay server with Ctrl+C. In a clean environment with an NVIDIA CUDA GPU, install the measured stack and download the two pinned Qwen checkpoints (about 4.1 GB of weights).

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_models.py models
python serve.py --models models --open
```

Open [the local page](http://127.0.0.1:8765/), select a case and edit the evidence or question. The server runs one request at a time on this computer. The case selector changes the replay. **Restart the server to change live inference.**

| Append to `python serve.py --models models --open` | Live decoder |
|---|---|
| No flags | Standard FP16 |
| `--precision nf4` | 4-bit target |
| `--draft` | Original draft window up to four tokens |
| `--graphs` | Standard FP16 with CUDA Graphs |
| `--graphs --draft` | V7 with one draft token per block |

Graph capture takes time at startup. Its 512 cached positions include the prompt and generated context. Shorten the excerpt or omit `--graphs` for long inputs. Live English questions use an English prompt. Only the archived prompts have reference scores.

## Code and data

- [Greedy verifier](engine.py) · [Evaluation](tasks.py) · [Draft variants](experiments/variants.py) · [CUDA Graphs and KV buffers](experiments/replay.py)
- [FP16 and NF4 runs](results/runs/) · [Profiling](experiments/profile/) · [Paired runs](experiments/runs/) · [Layer audit](results/quant-audit.json)
- [Benchmark commands, experimental controls and limitations](EXPERIMENTS.md) · [MIT license](LICENSE)

Andy Wang. Codex assisted with implementation, testing, editorial review and documentation. The manufacturers publish the source documents. Qwen publishes the [1.5B target](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [0.5B draft](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The PDFs and model weights are obtained separately.

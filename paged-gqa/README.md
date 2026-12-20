# Paged GQA decode in Triton

[Chunked prefill and shared graph memory](chunked/) · [Long inputs and memory](chunked/results/measurements.csv) · [Offline report](chunked/index.html)

[Mixed scheduling and dynamic prefill](mixed/) · [Three-engine benchmark](mixed/results/http.csv) · [Offline report](mixed/index.html)

[Same-environment vLLM comparison](versus/) · [HTTP data](versus/results/http.csv) · [Controlled request arrivals](versus/results/diagnostics.json)

**[Multi-step inference and HTTP measurements](streaming/)** · [Packed prefill](streaming/packed.py) · [Run the service](streaming/README.md#run-the-service)

[Interactive latency plots](https://matt1919.github.io/instrument-llm-lab/paged-gqa/) · [Kernel](paged_gqa.py) · [All timings](results/bench.csv) · [Measurement notes](RESULTS.md)

A batch of four instrument questions has one long manual and three short prompts. At the first decode step, the four requests have 1,712, 226, 225 and 257 tokens of history. The [original service](../online/) gathers the pages of each request before calling PyTorch attention. Here, two Triton kernels read the cache through the page table. One runs the entire reduction in a single pass. The other splits the history into ranges and merges the partial results in a second launch.

![Table 1. Single pass took 58.948 microseconds in eager mode. Split KV took 9.236 microseconds in CUDA Graph replay.](results/comparison.svg)

**Which path would I use?** For this RTX 5070, one pass in eager mode and split KV for a captured graph. With both tile sizes fixed at 32, splitting won all 16 shapes in graph replay and lost all 16 in eager execution by median time. Six of the eager intervals include parity. The geometric mean of one-pass time divided by split time was 3.51× with replay and 0.65× without it.

![Layer time in microseconds for batch size four. Three lines compare the folded PyTorch control, single pass and split KV.](results/latency-b4.svg)

*Figure 1. Each point is the median of 35 paired rounds. The y-axis is logarithmic. [Change the batch size](https://matt1919.github.io/instrument-llm-lab/paged-gqa/#curves) or inspect [all 36 timing rows](results/bench.csv).*

## What the measurements cover

- **One layer.** Eight calls per timing block, with warm inputs and precomputed metadata. On 16 shapes the split implementation averaged 8.25× over the fastest of three paged-input SDPA controls in graph replay and 1.91× in eager mode. Each figure is a geometric mean. [Paired timings](results/bench.json)
- **Setup plus 28 attention calls.** Each layer has its own input buffers. One pass with 64-token tiles averaged 2.95× over a whole-page gather and folded SDPA on four shapes. This synthetic test excludes the other model layers, KV writes and sampling. [Wall times](results/step.json)
- **Model output.** Qwen2.5-1.5B-Instruct ran one decode step after a shared prefill. The split implementation replaced attention in all 28 layers. All 19 greedy second-token IDs agreed with Transformers SDPA. The 140 layer-by-batch comparisons also passed against dense FP32 attention. [Model checks](results/model.json) · [Subsequent multi-token checks](streaming/results/prefill/validation.json)

The [first HTTP comparison](../online/README.md) uses the original service. The [streaming study](streaming/) reruns that service alongside the Triton paths. The [earlier profile](../diagnostics/) explains why KV expansion was worth investigating.

## Operator

```python
from paged_gqa import DecodePlan
from reference import sample

q, k, v, table, lengths = sample([1712, 226, 225, 257])
plan = DecodePlan(table, lengths, k.size(0), splits=1, tile=64)
out = plan.run(q, k, v)
```

Queries are contiguous FP16 tensors of shape `[batch, 12, 128]`. Each of K and V has shape `[pages, 16, 2, 128]`. A batch row maps positions to physical pages using an int32 table on the GPU. Lengths are positive int32 counts including the newest key. The caller applies rotary position embeddings and writes the cache.

Each program handles six Q heads that share one KV head. A 16-row tile pads the matrix multiplication, and stores are masked to six rows. The kernel keeps the running maximum, softmax denominator and weighted sum in FP32. For split KV, each partition saves its normalised output and log mass. The merge weights each partition by its mass, masking unwritten slots. The split plan in Table 1 reserves 774 KiB of reusable scratch.

Omit `splits` and `tile` to use the calibrated split heuristic. Creating a plan synchronises with the host to validate metadata. Reuse a plan across layers with identical lengths and mappings. Rebuild it when either changes. Use separate plans on concurrent streams. Only full-history, single-token inference is supported.

## Reproduce

Run from this directory. To check the recorded measurements on a CPU, use Python 3.11 or newer. No packages are required for these two commands.

```sh
python verify.py
python report.py
```

For a new GPU run, work in a fresh copy because the scripts replace their outputs. The recorded environment used Python 3.12, PyTorch 2.11.0+cu130, Triton 3.6.0 via triton-windows 3.6.0.post26 and Transformers 5.7.0. See [requirements](requirements.txt) and the [benchmark protocol](PROTOCOL.md).

```sh
python test_decode.py
python calibrate.py
python benchmark.py
python benchmark.py --profile
python step_check.py
python model_check.py --model /path/to/model-snapshot --trace ../online/http.jsonl
python report.py
python verify.py
```

The optional model check reads a local [pinned model snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) and validates its weights against the [trace](../online/http.jsonl). A complete new report requires a matching model check. Keep partial reruns separate from the recorded results.

## Source map

- [paged_gqa.py](paged_gqa.py) contains the operator and metadata validation. It imports only Torch and Triton.
- [reference.py](reference.py) provides synthetic pages, an FP32 oracle and SDPA controls. [test_decode.py](test_decode.py) exercises invalid metadata, shared prefixes and poisoned padding.
- [cases.py](cases.py) defines inputs. [timing.py](timing.py) handles paired CUDA timings. [benchmark.py](benchmark.py), [step_check.py](step_check.py) and [model_check.py](model_check.py) are separate entry points.
- [analysis.py](analysis.py) estimates effects and intervals. [figures.py](figures.py) renders the SVGs. [report.py](report.py) writes the tables and page.

Code and tests were developed with AI assistance.

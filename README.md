# Instrument LLM Lab

A single-GPU study of quantization and speculative decoding on precision-instrument manuals. Ask for two neighboring models’ specifications, an instrument command, or a revised test record. Every bundled question includes an English evidence card, a Chinese request, a typed answer key and the manufacturer's PDF page.

[Open the interactive results](https://matt1919.github.io/instrument-llm-lab/) · [中文说明](README.zh-CN.md) · [Questions and sources](data/README.md)

![Measured request latency, peak GPU memory and exact answers across four configurations](figures/benchmark.png)

## Results

| Target and decoding | Exact / 24 | Fields / 56 | Median request | Output tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| FP16 | 22 | 52 | 1.256 s | 23.5 | 2.91 GiB |
| FP16 + draft | 22 | 52 | 1.253 s | 18.5 | 3.84 GiB |
| NF4 | 19 | 46 | 1.424 s | 17.1 | 1.19 GiB |
| NF4 + draft | 19 | 46 | 1.491 s | 15.8 | 2.11 GiB |

**FP16 with ordinary greedy decoding is the local default.** NF4 saved 59.2% of peak allocated memory in ordinary decoding. On the unseen R&S subset it answered 9/12 exactly, compared with FP16's 11/12. On one question NF4 selected the frequency limit for the wrong current range. [Inspect the errors](results/error-notes.md)

Speculation reproduced every token and stop status in all 144 same-precision paired requests. The draft acceptance rates on the test set were 72.6% for FP16 and 71.0% for NF4. Throughput fell with both targets. On FP16 the median total time changed by 3 ms while p95 rose from 2.29 to 3.36 s. This implementation and workload favor ordinary decoding on this GPU.

The independent NF4 packer matched every packed byte on the three sampled weight slices. Input-channel scaling reduced relative layer-output MSE on developer prompts by about 18–29% across those slices. This is a local projection result. The full-model task scores above use standard NF4. [Quantization audit](results/quant-audit.json)

The browser shows each actual answer alongside the source and the scoring decision. To ask a new question or supply your own excerpt, start the local server with model weights. The public site replays the GPU experiment and does not require a GPU.

<details><summary>Interactive results preview</summary>

![Interactive benchmark with a frozen R&S accuracy-table question and the model's recorded answer](figures/demo.png)

</details>

## Reproduce

The recorded setup uses Python 3.11 and CUDA on an RTX 5070. In a clean environment, install a compatible CUDA PyTorch build, then install the remaining packages. These commands show the version used for the measurements.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_models.py models
python serve.py --models models --precision fp16
```

Open **http://127.0.0.1:8765**. For the lower-memory mode use `--precision nf4`. Add `--draft` to enable the 0.5B assistant. The downloader verifies the pinned files, including both weight digests. Allow about 4.1 GB for the two weight files. Replay only needs Python: `python serve.py`. To verify the published scores without a GPU, run `python verify_archive.py`.

```bash
python -m unittest -v test_lab
python run_suite.py --models models --output work/runs
python report.py --raw work/runs --out work/report
```

Each configuration runs in a fresh process. Model loading is excluded. One warm-up precedes two passes over identical, seeded case orders at batch size one. Each request starts with an empty KV cache and a 128-token cap. Timing starts before tokenization and ends after GPU synchronization. Peak VRAM means PyTorch peak allocated GPU memory, including the draft model and caches when used. It excludes allocator reservations, other processes and driver memory. Throughput counts final output tokens over the full request time. These are warm Windows desktop measurements with a small, fixed workload.

## Implementation

- [Decoder](engine.py). The FP16 0.5B draft proposes up to four tokens. One target forward pass verifies the block. At the first difference, keep the accepted prefix, rewind the caches and use the target token. A fully accepted block may also emit a target bonus token. The previous correction is included in the next verification pass. Greedy decoding and a shared tokenizer keep the comparison interpretable. [Speculative decoding paper](https://proceedings.mlr.press/v202/leviathan23a.html)
- [Quantization audit](quant_audit.py). The deployed model uses bitsandbytes packed NF4 with FP16 compute. An independent reference packs two code indices into one byte with a shared absmax per 64 weights. The audit compares the actual packed bytes to the library and tests activation-informed scaling on selected Q-projection rows. The matrix experiment has its own results. It does not alter the deployed four configurations.
- [Test harness](test_lab.py). A deterministic CPU model exercises 264 draft/target trajectories, including full acceptance, rejection inside a block, early EOS and output caps. The report also compares actual GPU token IDs to ordinary greedy output at the same target precision, including stop status.
- [Raw measurements](results/runs/) include per-request outputs, token IDs, proposed/accepted block lengths, timing, strict field scores and environment manifests. [Prompt development](results/development/) preserves the two FP16 developer runs. They differ by one synthetic formatting example. [Summary and parity](results/summary.json) can be rebuilt with the report script.

To reproduce the layer experiment, download the K_MAN PDF linked in [the source list](data/source-urls.json). The script checks its digest and extracts at most 96 tokens from each of PDF pages 503–534. The 32 calibration passages are separate from the cited test pages. The 12 developer prompts are used to measure layer-output error after choosing the scale on calibration text.

```bash
python quant_audit.py --models models --manual manuals/truevolt.pdf --output work/quant-audit.json
python inspect_parity.py --models models --raw work/runs --out work/parity-probes.json
```

## Scope and credits

This is an evidence-supplied reading benchmark. Source selection is explicit. The model receives the selected evidence and requested JSON keys. Exact scoring checks values, types, keys and presence of the requested Chinese note. The content of the free-text note requires human review. No physical instrument is connected.

Qwen provides the pretrained models. Vendor documents remain with their publishers. This repository contains original questions, evidence summaries, code and measured outputs. [Target model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Draft model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [MIT license for the project](LICENSE)

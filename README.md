# Instrument LLM Lab

Does a smaller model drafting ahead actually help a desktop GPU answer instrument questions? On an RTX 5070, Qwen2.5-1.5B accepted 72.6% of the draft tokens at FP16. End-to-end throughput still fell from 23.5 to 18.5 output tokens/s, so the local demo defaults to ordinary FP16 decoding.

[Try the interactive results](https://matt1919.github.io/instrument-llm-lab/) · [中文说明](README.zh-CN.md)

![Request latency, peak allocated GPU memory and exact answers for four configurations](figures/benchmark.png)

The 24 frozen questions each come with a short excerpt of the relevant Keysight, HIOKI or Rohde & Schwarz manual. FP16 returned the requested structured answer on **22/24**. Packed NF4 reduced peak allocated memory from **2.91 to 1.19 GiB** and passed **19/24**. On the HMC8012's 2 A range, FP16 read the frequency limit as 5 kHz. NF4 picked 10 kHz from the neighboring range. [Compare that answer](https://matt1919.github.io/instrument-llm-lab/?case=R11&mode=nf4-solo)

A correct JSON record can still contain a misleading sentence. On an uptime question, NF4 got all four numbers right and assigned the wrong units in its Chinese note. We scored the note separately on all ten held-out record edits. [Inspect the uptime answer](https://matt1919.github.io/instrument-llm-lab/?case=T03&mode=nf4-solo) · [Review rubric and verdicts](results/note-review.md)

## Reproduce

The public demo replays measured answers. To ask a new question or paste your own excerpt, run the local server on a CUDA GPU. The recorded environment used Python 3.11.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_models.py models
python serve.py --models models --precision fp16 --open
```

The two model files total about 4.1 GB. Use `--precision nf4` to save memory, or `--draft` to try speculative decoding. To check the published scores with just Python, run `python verify_archive.py`. [Benchmark commands and measurement method](EXPERIMENTS.md)

## Under the hood

The [greedy verifier](engine.py) accepts a matching prefix and rewinds the KV caches on a mismatch. All 144 paired GPU requests reproduced the ordinary decoder's token IDs and stop condition at the same precision. Deployment uses bitsandbytes for NF4. The [reference packer](quant_audit.py) matched its bytes on three sampled weight slices.

[Source documents and questions](data/README.md) · [Raw GPU runs](results/runs/) · [License](LICENSE)

Codex assisted with implementation, debugging and documentation. The instrument manufacturers publish the manuals, and Qwen publishes the [target](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [draft](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) models.

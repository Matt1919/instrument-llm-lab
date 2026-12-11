# Reproducing the GPU measurements

Use the CUDA environment and pinned Qwen models from the [quick start](README.md#reproduce). To run all four configurations from scratch:

```bash
python -m unittest -v test_lab
python run_suite.py --models models --output work/runs
python report.py --raw work/runs --out work/report
```

Each configuration runs in a fresh process. One warm-up precedes two passes over the same seeded case orders at batch size one. Each request starts with an empty KV cache and a 128-token cap. Timing starts before tokenization and ends after GPU synchronization. Loading the model is outside that interval. Peak VRAM is allocated by PyTorch and includes any draft model and caches. Throughput counts final output tokens divided by full request time.

The field score counts the first pass. The ten archived record edits also have a [retrospective prose review](results/note-review.md). To replay the published results without downloading model weights, run `python serve.py` and open http://127.0.0.1:8765.

For the layer experiment, download the K_MAN PDF from [the source list](data/source-urls.json). Its digest is checked before extracting up to 96 tokens from each of PDF pages 503–534. Channel scales are selected on those 32 calibration passages. The 12 developer prompts measure the change in layer-output error. The reduction of 18–29% applies to three sampled Q-projection slices. Task-level NF4 scores use the standard deployed model.

```bash
python quant_audit.py --models models --manual manuals/truevolt.pdf --output work/quant-audit.json
python inspect_parity.py --models models --raw work/runs --out work/parity-probes.json
```

[Decoder paper](https://proceedings.mlr.press/v202/leviathan23a.html) · [Prompt development runs](results/development/) · [Paired tokens and timings](results/summary.json) · [Layer results](results/quant-audit.json)

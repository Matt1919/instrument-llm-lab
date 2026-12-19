# Where decode time went

[中文实验记录](README.zh-CN.md) · [Protocol](PROTOCOL.md) · [Reproduction details](REPRODUCE.md) · [Subsequent paged attention experiment](../paged-gqa/)

Two costs show up in instrument QA. Long manuals force short prompts to carry padding, and structured answers spend much of the output step scoring tokens the grammar excludes. These experiments measured the two costs separately on an RTX 5070.

**Output projection.** The [upstream GSP implementation](https://github.com/StealthEyeLLC/grammar-sparse-projection/tree/840d17ad198c61b6f4da4c6f9c57ffccbce21e9a) was evaluated at a fixed revision. In the Qwen3.5-2B paired runs the median GPU decode speedup was 1.044× on the tool example. A separate four-row projection test measured 0.775 ms dense and 0.177 ms sparse with all rows constrained. Opening a single row removed the advantage, with 0.778 ms dense and 0.791 ms sparse. [Paired estimates](pair_stats.json) · [Mixed masks](mixed-head.json)

**Prefill.** With all requests already queued, processing the three short prompts separately from a long prompt reduced median paired completion time by 29.07% across ten comparisons. The groups shared the later decode batch. This is an offline comparison. Waiting for a group in an online system could change the result. [Matched timings](padding.json)

**Cache reads.** In the mixed batch, repeating the KV heads accounted for about 23% of attributed GPU activity on the first decode step. Updating and reading the cache accounted for about 3%. This motivated a [direct paged implementation](../paged-gqa/paged_gqa.py). The percentages alone cannot predict a service speedup. [Activity breakdown](kv-attribution.json) · [Service replay](http-local.jsonl)

## Check the records

From this directory with Python 3.11+, run the following commands to rebuild the paired estimates, aggregate the saved trials and verify the observations. No GPU is needed.

```sh
python stats.py
python summarize.py
python verify.py
```

The source revision of [Instrument LLM Lab](https://github.com/Matt1919/instrument-llm-lab/tree/1fddcc6d933b5e470af01946262721efb6aee612) used for the original service is pinned. The optional `--sources` flag requires that checkout, the upstream GSP checkout and model weights. For new GPU measurements use a clean directory and the [two environments described here](REPRODUCE.md). The q25 and q35 subdirectories retain the upstream naming convention for paired runs. Model paths in the saved measurements are replaced by public model identifiers.

[Pair driver](pair.py) · [Mixed projection](mix.py) · [Service profiling](profile_lab.py) · [Matched padding test](pad.py) · [Validation log](audit.log)

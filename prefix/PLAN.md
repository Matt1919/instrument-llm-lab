# Prefix reuse experiment plan

The original five-pass timing run is a pilot. Its ~98% reusable prompt motivates a test with partial hits. Question: on this one GPU, how does the benefit change if only part of the same input is already cached? Expect larger savings as more tokens are cached. No guaranteed improvement at small sizes.

- Frozen sources: data/cases.jsonl (36 evidence cards and 24 test questions) and experiments/data/fresh.jsonl (8 follow-ups that reuse source material). Build the reference only from the original cards. Never insert gold answers. Keep the chat template and input token IDs identical across arms.
- Qwen2.5-1.5B-Instruct, FP16, SDPA, batch one, greedy. Cache 0 (full prefill), 256, 848, 1280 or 1692 leading tokens. Compare the same question within each round. This varies the reusable portion, not traffic hit probability.
- Warm each arm, then run all 24 questions for three rounds with shuffled questions and arm order, seed 42. Stop after the fixed schedule. Record model-side first-token wall time, first token, per-prefix setup time and logical key/value bytes. Do not select the best run.
- Primary effect: median paired time saved in ms. Use per-question medians across rounds and resample 24 questions with replacement for a percentile interval (10,000 draws, seed 42). Also display pooled medians and per-round results. These intervals describe question mix within one run, not variability across GPUs or deployments.
- Check the eight follow-ups separately. Compare greedy sequences up to 16 tokens or EOS at every prefix length. Preserve all mismatches. Report counts, not answer accuracy. No tuning based on these cases.
- Time from device-resident inputs through the synchronised first greedy token. Exclude initial cache creation, truncation, request scheduling and network. A separate setup measurement illustrates how many repeated hits would cover prefix preparation in this single-stream setting.

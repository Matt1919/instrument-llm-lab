# Questions and stopping rules · 15 December 2026

Start from c733010 and its pinned Qwen2.5-1.5B-Instruct checkpoint. These are exploratory systems experiments on one RTX 5070, FP16, greedy selection. Freeze outputs and record mismatches, including unfavorable results. Keep the live server unchanged.

## Dispatch

The earlier full-prefill mask change may also change the representation of grouped-query attention (GQA) entering SDPA. Cross implicit versus explicit causal masking with native GQA versus expanded KV heads at identical inputs. Use the first eight test prompts from the long-manual protocol, warm up twice per configuration, then run three shuffled rounds (seed 73). Collect synchronized wall time through first-token selection. Profile a separate forward for each arm on the first prompt, retaining operator counts, actual SDPA argument metadata and CUDA kernel aggregates when available. Compare first tokens. If operator paths and timings do not separate, leave the mechanism open.

## Scheduling and memory

Compare serial requests, fixed waves of four, continuous admission up to four and continuous admission with a different KV allocation policy. Use the original test split in file order, a fixed heterogeneous budget pattern [32, 4, 8, 16] and a burst at time zero. Stop at EOS or budget. Use the eight follow-up questions as a separate workload with a uniform cap of 12. These are existing examples, not an independent accuracy benchmark. Use a one-request native Transformers cache as token reference. Run one warm-up per policy then three seeded permutations of all policies (seed 97). No selection of the fastest pass.

Measure output tokens per wall second, queue-inclusive median first token and nearest-rank p95 completion from the burst. Report every round, exact token comparisons and deterministic peak occupied KV slots, waste and allocation reuse. Distinguish occupied capacity from preallocated memory. Validate page ownership and reclamation, invalid requests, mask and position correctness and prefix-independent isolation. A continuous scheduler may lose on uniform requests or if prefill stalls decode. A paged KV store may cost throughput when gathering dense attention inputs. Do not assume either intervention wins.

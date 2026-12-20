# Follow-up to the first pass

The first separate-process pass showed higher long-input latency in the new worker. Its unchanged single-sequence decode path was also slower. To check sensitivity to process order, run one additional same-model experiment after the main grid. Keep its samples separate. Do not change the benchmark candidate.

- Use the identical weights with separate page tables, KV tensors and graph objects. The two workers never run concurrently. Alternate the order of the two single-manual tests in 20 balanced, shuffled repetitions.
- Also interleave three admissions in shuffled order. Inject the same 1,720-token manual into three resident streams on the old worker, on the new one at 896, and on the new one with budget 2,048 to fit this admission in one pass. One initial repetition per condition is warmup.
- Compare median elapsed times and paired differences in milliseconds. Include all repetitions. Check existing outputs and incoming tokens in every trial. Run the endpoint probe after timing. Exclude these timings and the co-resident allocations from the main throughput and memory results.

## Results

| Condition, ms | Published | New, whole | New, default | Paired shift vs published |
|---|---:|---:|---:|---:|
| Single manual to first token | 117.89 | — | 113.58 | −5.17 |
| Existing requests to next token | 119.15 | 115.67 | 58.65 | −61.85 |
| Arriving manual to first token | 119.15 | 115.67 | 117.07 | −1.30 |

The default worker used a single forward when alone. It led the previous worker in all 20 paired solo trials. The main separate-process comparison had the opposite ordering. This reversal limits any standalone speed claim.

With the new worker held fixed, reducing the budget from 2,048 to 896 advanced the resident streams 57.76 ms earlier and delayed the incoming first token by 2.18 ms. These are medians of differences within repetitions. The resident streams advanced sooner in 20 of 20 tests, and the incoming manual started sooner in 4 of 20. See [trial order and raw clocks](results/paired.json).

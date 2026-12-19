# Follow-up design

After the first comparison, keep graph-split as the fixed control for a change to prefill. It had the lowest mixed-batch decode step time, but burst TTFT remained high. Test whether removing prompt padding and the history gather helps. Do not infer isolated effects of either change from this combined comparison.

Use seeds 701–705. Draw five short requests and one long manual from the same frozen examples. Use a new mix and arrival jitter for each seed. Keep the same order and offsets across methods. A burst does not guarantee a fixed admission order, so record actual prefill groups. Retest the original service and graph-split. Compare packed split, packed single and packed folded SDPA. Keep eager sampling, scheduling and decode unchanged. Run the original trajectory and cancellation checks.

Time the first step on one fixed mixed batch and one short batch separately, with seven shuffled repetitions per method. Include host preparation, cache writes and reading the first tokens on the host. No queue or HTTP in that check. Treat end-to-end timings as descriptive for this single PC. Do not combine observations from the two experiments.

# Measurement notes

## Tile size and launch mode

Holding tiles at 32 tokens, the geometric mean of one-pass time divided by split time was **3.51×** in graph replay and **0.65×** in eager mode. All 16 graph intervals favour splitting. In eager mode 10 of 16 intervals favour one pass and the other 6 include parity. This matched-tile comparison avoids attributing a tile-size change to split parallelism.

The split kernel exposes more work in parallel, particularly when a small batch provides only two KV heads per request. It also adds temporary storage and a second launch. The result is consistent with dispatch and scheduling overhead affecting eager timings. Separate CPU scheduling, bandwidth and occupancy measurements would be required to assign the cause more precisely.

## One mixed batch

The sequence lengths **[1712, 226, 225, 257]** are the first four manual-QA prompts after appending one token. Timed tensors are synthetic. Real activations were used separately for verification.

| Method | CUDA Graph µs | Eager µs | Device activities per call | Extra allocation during call |
|---|---:|---:|---:|---:|
| Triton split, 32-token tiles | 9.236 | 98.172 | 2 | 12,288 B |
| Triton one pass, 32-token tiles | 48.776 | 63.480 | 1 | 12,288 B |
| Triton one pass, 64-token tiles | 36.964 | 58.948 | 1 | 12,288 B |
| Whole-page gather + folded SDPA | 128.660 | 239.608 | 7 | 7,906,816 B |
| Token gather + repeat + SDPA | 257.228 | 288.124 | 8 | 49,980,928 B |
| Token gather + native GQA API | 463.968 | 561.508 | 22 | 148,519,424 B |
| Resident folded SDPA | 123.116 | 143.744 | 5 | 26,112 B |
| Resident native GQA API | 464.564 | 509.016 | 20 | 140,638,720 B |

The split plan also reserves **792,576 B** of FP32 scratch before each timed layer, reused across layers. For this shape, scratch plus the output totals 804,864 B. Extra allocation means peak PyTorch allocated bytes above the prepared state, excluding metadata, model inputs, allocator reservations, graph pools and non-PyTorch allocations. These counts differ from memory traffic and total VRAM. See the [separate profiler run](results/profile.json). Its ten-call traces count device events directly, including Triton launches with no parent ATen operation.

The eager profiler on this installation shows the native GQA path using matrix multiplication and softmax operations. Folded SDPA uses the efficient attention path. Folding treats six Q heads sharing the same history as six SDPA query rows for each KV head. All six can see every valid key. This construction assumes single-token decode.

For split KV against the fastest paged SDPA on this example, the ratio was **13.93× [12.99, 14.29]** under graph replay and **2.44× [1.94, 2.61]** under eager dispatch. The single-layer graph result excludes plan creation. The separate setup diagnostic in this run cost 214.25 µs for a split plan and 455.50 µs for the general SDPA preparation object. That object creates indices for multiple controls, so its setup time is unsuitable as the cost of just folding.

## Include the setup

Each paired block builds a new plan for an existing GPU page table, then evaluates 28 independent attention inputs with the same lengths and distinct buffers. The folded control builds only page indices and the requisite mask. Time uses a synchronised wall clock, including Python dispatch, plan validation or control preparation and 28 calls. Rebuilding the plan for each layer would count the same metadata 28 times.

| Shape | Folded SDPA ms | Split ms | One pass (64) ms | SDPA / one pass |
|---|---:|---:|---:|---:|
| B1, 256 | 3.894 | 1.881 | 1.266 | 3.08× |
| B4, 1024 | 5.808 | 3.258 | 2.260 | 2.57× |
| Manual QA mix | 7.793 | 3.149 | 2.117 | 3.68× |
| B8, 2048 | 5.218 | 3.008 | 1.996 | 2.61× |

The 2.95× one-pass geometric mean covers four synthetic blocks. This proxy includes only attention. It does not chain attention outputs into the next layer. Absolute times across shapes need care, with substantial variation on a desktop system. Compare implementations within paired runs. [Raw wall-clock samples](results/step.json)

## Validation

- [Unit tests](results/tests.txt) exercise non-monotonic page IDs, 15/16/17 and 31/32/33 boundaries, NaN-filled padding, shared prefix pages, private tails, altered queries, unused scratch and invalid metadata. Worst absolute error across 21 edge comparisons was 0.0006893.
- For the 16 timed synthetic shapes, all eight implementations were checked against an independent per-sequence FP32 oracle with TF32 disabled, atol and rtol 0.003. Maximum absolute split error was 0.000261. Captured outputs were checked against eager. The folded control assumes finite physical padding in these performance fixtures.
- The [offline model check](results/model.json) uses Qwen2.5-1.5B-Instruct, with five left-padded batches totalling 19 prompts. Prefill uses Transformers SDPA. The first greedy token is then supplied to both paths. The candidate repages K and V and runs split GQA on all 28 layers of that decode step. Each layer output is checked against dense FP32 attention on the candidate's own Q, K and V. A second FP32 oracle verifies repacking.
- All 140 layer-by-batch comparisons passed at atol 0.01 and rtol 0.005. Maximum absolute layer error was 0.0038033. Maximum per-layer RMS error was 0.000276 or less. Maximum logit difference from the SDPA branch was 0.046875. **19 of 19 second-token argmax IDs matched**. This test does not establish bitwise equivalence or multi-token parity.

## Experimental design

- The [calibration sweep](results/calibration.json) used seed 776 and three shapes. The evaluation uses fresh seeds 9500–9515. Three shapes overlap calibration. Excluding those three, the split-vs-paged-SDPA geometric means are 8.18× graph and 1.91× eager. The split heuristic targets two 32-token tiles per partition, subject to power-of-two rounding, a floor of eight when possible and a cap of 32. Empty work exits early.
- One-layer timing covers B = 1, 2, 4, 8 crossed with 256, 1024, 2048 visible tokens plus four mixed shapes. Each mode uses 35 paired rounds in random implementation order, eight calls per timed block. CUDA events measure elapsed stream time including possible submission gaps. Each graph contains eight fixed-address invocations. Warm-up, compilation, capture and metadata setup are excluded. Reuse of tensors may favour cache hits.
- The denominator of each reported speedup is the measured candidate median. The numerator is the smallest median among the three paged-input PyTorch controls for that shape and mode. Folded won 13 graph cases and 15 eager cases. Graph replay for one sequence also favoured native GQA and repeat in some cases. Two free prepacked controls isolate the effect of avoiding page gathers. Against the faster prepacked control, split averaged 7.53× graph and 1.08× eager.
- 95% percentile intervals use 2,000 paired resamples of timing rounds, recomputing the winning control on each resample. They describe this session's noise only. The eager B4, 256 split-vs-SDPA interval spans 0.92× to 3.41×, despite a 1.85× point estimate. No adjustment for multiple comparisons. No second GPU or independent host was measured.
- [All rows and intervals](results/bench.csv) · [Raw event samples](results/bench.json) · [Derived summaries](results/summary.json). The CSV reports times in µs. "single" and "vs_single" use the 64-token one-pass control. "same_tile" uses the 32-token one-pass control.

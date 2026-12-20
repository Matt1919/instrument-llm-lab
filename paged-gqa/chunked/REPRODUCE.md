# Reproduce the long-input comparison

Run at the repository root. The archive audit needs Python 3.12+ and the standard library.

```powershell
$env:PYTHONPATH = "$PWD/paged-gqa;$PWD"
python -m unittest chunked.test_layout mixed.test_layout
python -m mixed.report
python -m chunked.report
```

The matched run uses the [same environment](../versus/README.md#controls-and-scope) and [pinned model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) as the earlier study. The audit checks the environment, source and weight hashes against the archive. Use a fresh output directory for every run. Run the workers serially.

```powershell
$model = 'D:/models/Qwen2.5-1.5B-Instruct'
$out = 'work/long-input'
$env:HF_HUB_OFFLINE = '1'
$env:VLLM_ENABLE_V1_MULTIPROCESSING = '0'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
$env:VLLM_NO_USAGE_STATS = '1'
$env:VLLM_HOST_IP = '127.0.0.1'
python -m chunked.verify --model $model --output "$out/checks.json"
if ($LASTEXITCODE) { throw 'Verification failed' }
foreach ($case in 'private1','mixed1','vllm1','chunked1','chunked2','vllm2','mixed2') {
    $worker = $case.Substring(0,$case.Length-1)
    $repeat = $case.Substring($case.Length-1)
    python -m chunked.bench --model $model --engine $worker --run $repeat --output "$out/$case"
    if ($LASTEXITCODE) { throw "Failed $case" }
}
python -m chunked.paired --model $model --output "$out/paired.json"
if ($LASTEXITCODE) { throw 'Paired run failed' }
python -m chunked.report $out --write
python -m chunked.report $out
```

`private1` measures only warm memory with a separate pool per prompt graph, using the new code and all 28 sizes. The next six workers use reverse order on pass two. Their memory measurements are taken before the extra controlled arrivals. The [sensitivity run](SENSITIVITY.md) hosts two workers in a single process and stays out of the main comparison.

## Serve on loopback

```powershell
python -m chunked.serve --model $model --port 8080
```

In another terminal set the same Python path and run `python -m streaming.client --key R08-manual`. The transport accepts token IDs only. For a startup and health check that exits automatically add `--check --port 0` instead of `--port 8080`.

## Reading the raw data

- `http.jsonl` records each planned and actual send, queue duration, timestamps and token IDs. The worker driver records an emitted prompt length only at the final slice. Intermediate slices can advance existing streams without emitting a new first token. The chunk counters reconcile partial prompts, resumed fragments, token counts and actual CUDA graph replays.
- `fixed.jsonl` contains seven samples per shape per pass. For the mixed batch the long job has produced one token and each shorter job has produced three when the last first token arrives. All jobs decode to 11 tokens. Reported total time includes all slices. Separate CUDA probes in `events.jsonl` cover different graph boundaries between engines.
- `arrivals.jsonl` records the elapsed time after each scheduler step, the progress of each resident request and the first emission for the incoming job. Each case has 12 measured trials per pass plus an unrecorded warmup.
- `meta.json` contains the exact engine configuration, environment, source digests, allocator samples and number of distinct prompt graph pool handles. `peak_http` measures active tensor storage tracked by PyTorch. `peak_reserved` also counts allocator cache and covers the fixed tests. No device-wide figure is inferred.

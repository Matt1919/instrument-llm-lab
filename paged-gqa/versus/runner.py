"""One warmed engine per process. No network access beyond the loopback service."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

os.environ.update(
    {
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "HF_HUB_OFFLINE": "1",
    }
)

import torch
from online.transport import Job, Server, replay
from streaming.workload import read_trace, save

from .design import BATCHES, ENGINES, ROOT, SOURCES, TRACE, fixed, traces


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment(folder, first):
    result = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        packages={
            k: version(k) for k in ("torch", "triton-windows", "transformers", "vllm")
        },
        trace=digest(TRACE),
        sources={k: digest(ROOT / k) for k in SOURCES},
    )
    for key, path in [
        ("weights", "model.safetensors"),
        ("tokenizer", "tokenizer.json"),
        ("template", "tokenizer_config.json"),
    ]:
        result[key] = digest(folder / path)
        if result[key] != first["env"][key]:
            raise ValueError(key)
    return result


def setup(name, path, first):
    if name == "local":
        from streaming.packed import create
        from streaming.workload import load, warm

        method = "graph-packed-split"
        engine = create(load(path, first), method)
        warm(engine, method, first)
        cfg = dict(
            method=method,
            pages=engine.pool.table.count,
            kv_bytes=engine.pool.pool.storage.nbytes,
            captures=[
                list(k) for k, v in engine.model.states.items() if v.graph is not None
            ],
        )
    else:
        from online.compare import CONFIG, Adapter

        CONFIG.update(
            enforce_eager=False,
            block_size=16,
            kv_cache_memory_bytes=224 * 2**20,
            max_num_batched_tokens=8192 if name == "vllm" else 2048,
            compilation_config=dict(
                mode=0,
                cudagraph_mode="FULL_DECODE_ONLY",
                cudagraph_capture_sizes=[1, 2, 3, 4],
            ),
        )
        engine = Adapter(path, first["eos"])
        v = engine.model.vllm_config
        cc = v.compilation_config
        cfg = dict(
            args=CONFIG,
            pages=v.cache_config.num_gpu_blocks,
            kv_bytes=v.cache_config.kv_cache_memory_bytes,
            mode=str(cc.cudagraph_mode),
            captures=cc.cudagraph_capture_sizes,
            budget=v.scheduler_config.max_num_batched_tokens,
        )
        if cfg["mode"] != "FULL_DECODE_ONLY" or sorted(cfg["captures"]) != [1, 2, 3, 4]:
            raise RuntimeError(cfg)
    if cfg["pages"] != 512 or cfg["kv_bytes"] != 224 * 2**20:
        raise RuntimeError(cfg)
    return engine, cfg


class Graphs:
    """Count actual PyTorch graph replays. Only the diagnostic pass records CUDA events."""

    def __init__(self):
        self.count = 0
        self.events = None

    def __enter__(self):
        orig = torch.cuda.CUDAGraph.replay
        self.orig = orig

        def measured(graph):
            self.count += 1
            if self.events is None:
                return orig(graph)
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            result = orig(graph)
            b.record()
            self.events.append((a, b))
            return result

        torch.cuda.CUDAGraph.replay = measured
        return self

    def __exit__(self, *args):
        torch.cuda.CUDAGraph.replay = self.orig


class Driver:
    """Record which steps issued first tokens and which advanced existing streams."""

    def __init__(self, engine):
        self.active = engine.active
        self.free, self.add, self.release = engine.free, engine.add, engine.release
        self.advance = engine.step
        self.steps = []

    def step(self):
        start = time.perf_counter_ns()
        before = list(self.active.values())
        n = [len(j.tokens) for j in before]
        self.advance()
        end = time.perf_counter_ns()
        issued = [j for j, k in zip(before, n, strict=True) if len(j.tokens) > k]
        fresh = [len(j.ids) for j in issued if len(j.tokens) == 1]
        self.steps.append(
            [round((end - start) / 1e6, 4), fresh, len(issued) - len(fresh)]
        )


def http(engine, first, case, graphs):
    jobs = [first["jobs"][k] for k in case["keys"]]
    driver = Driver(engine)
    count = graphs.count
    with Server(driver) as server:
        rows = replay(server.server_address, jobs, case["offsets"])
    if engine.active:
        raise RuntimeError("undrained server")
    errors = [
        r["key"]
        for r in rows
        if "error" in r or r["tokens"] != first["oracle"][r["key"]]
    ]
    return dict(
        seed=case["seed"],
        load=case["load"],
        rows=rows,
        errors=errors,
        replays=graphs.count - count,
        steps=driver.steps,
    )


def block(engine, first, shape, rep, graphs, events=False):
    jobs = [Job(**dict(first["jobs"][k], limit=11)) for k in BATCHES[shape]]
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for job in jobs:
        engine.add(job)
    added = time.perf_counter_ns()
    iterations = 0
    while not all(j.tokens for j in jobs):
        engine.step()
        iterations += 1
        if iterations > 8:
            raise RuntimeError("prefill stalled")
    torch.cuda.synchronize()
    pre = time.perf_counter_ns()
    initial = [len(j.tokens) for j in jobs]
    count = graphs.count
    if events:
        graphs.events = []
    steps = 0
    while engine.active:
        engine.step()
        steps += 1
        if steps > 12:
            raise RuntimeError("decode stalled")
    torch.cuda.synchronize()
    finish = time.perf_counter_ns()
    row = dict(
        shape=shape,
        rep=rep,
        add_ms=(added - start) / 1e6,
        first_ms=(pre - added) / 1e6,
        decode_ms=(finish - pre) / 1e6,
        steps=steps,
        initial=initial,
        prefills=iterations,
        replays=graphs.count - count,
        errors=[j.key for j in jobs if j.tokens != first["oracle"][j.key][:11]],
    )
    if events:
        row["event_ms"] = [a.elapsed_time(b) for a, b in graphs.events]
        graphs.events = None
    return row


def append(file, row):
    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    file.flush()


def execute(args):
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    first, _ = read_trace()
    meta = dict(engine=args.engine, run=args.run, env=environment(args.model, first))
    save(path / "meta.json", meta)
    start = time.perf_counter()
    engine, cfg = setup(args.engine, args.model, first)
    meta.update(config=cfg, setup_s=time.perf_counter() - start)
    save(path / "meta.json", meta)
    cases = traces(first["jobs"], args.run)
    with Graphs() as g:
        for shape in BATCHES:
            sample = block(engine, first, shape, -1, g)
            print("Warm-up", sample, flush=True)
            if sample["errors"] or not sample["replays"]:
                raise RuntimeError(sample)
        for load in ("burst", "high"):
            case = next(c for c in cases if c["load"] == load)
            warm = http(engine, first, case, g)
            if warm["errors"] or not warm["replays"]:
                raise RuntimeError(warm)
        meta.update(allocated=torch.cuda.memory_allocated(), warm_replays=g.count)
        save(path / "meta.json", meta)
        torch.cuda.reset_peak_memory_stats()
        with (path / "http.jsonl").open("x", encoding="utf8", newline="\n") as log:
            for case in cases:
                sample = http(engine, first, case, g)
                append(log, sample)
                print(
                    args.engine,
                    args.run,
                    case["seed"],
                    case["load"],
                    sample["replays"],
                    sample["errors"],
                    flush=True,
                )
        meta.update(peak_http=torch.cuda.max_memory_allocated())
        save(path / "meta.json", meta)
        for events, name in [(False, "fixed"), (True, "events")]:
            with (path / (name + ".jsonl")).open(
                "x", encoding="utf8", newline="\n"
            ) as log:
                for shape, rep in fixed(args.run):
                    if events and rep >= 3:
                        break
                    sample = block(engine, first, shape, rep, g, events)
                    append(log, sample)
                    if sample["errors"] or not sample["replays"]:
                        raise RuntimeError(sample)
        print("Completed", args.engine, args.run, g.count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=ENGINES, required=True)
    parser.add_argument("--run", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.engine == "local":
        with torch.inference_mode():
            execute(args)
    else:
        execute(args)

"""Blocked paired CUDA timings. All setup, snapshots and JIT happen outside samples."""

import importlib.metadata as md
import json
import platform
import random
import statistics as st
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import triton


def write(name, payload):
    p = Path("results") / name
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(p)


def env():
    gpu = torch.cuda.get_device_properties(0)
    return dict(
        gpu=gpu.name,
        sm_count=gpu.multi_processor_count,
        capability=torch.cuda.get_device_capability(),
        memory_bytes=gpu.total_memory,
        os=platform.system(),
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        distribution=md.version("triton-windows" if sys.platform == "win32" else "triton"),
    )


@contextmanager
def worker():
    """Use a non-default stream for eager warmup as well as graph capture."""
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(stream):
        yield
        stream.synchronize()


def measure(methods, mode, rounds, inner, seed):
    if mode not in ("eager", "graph"):
        raise ValueError(mode)
    for fn in methods.values():
        for _ in range(6):
            fn()
    torch.cuda.synchronize()
    blocks = {}
    outputs = {}
    if mode == "graph":
        for name, fn in methods.items():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(inner):
                    outputs[name] = fn()
            blocks[name] = g.replay
            g.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(outputs[name], fn(), rtol=0.003, atol=0.003)
    else:

        def launch(fn):
            for _ in range(inner):
                fn()

        for name, fn in methods.items():
            blocks[name] = lambda fn=fn: launch(fn)
    rng = random.Random(seed)
    for _ in range(6):
        for fn in blocks.values():
            fn()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    end.synchronize()
    samples = []
    for _ in range(rounds):
        row = {}
        for name in rng.sample(list(blocks), len(blocks)):
            start.record()
            blocks[name]()
            end.record()
            end.synchronize()
            row[name] = start.elapsed_time(end) * (1000 / inner)
        samples.append(row)
    return samples


def medians(rows):
    return {k: round(st.median(r[k] for r in rows), 4) for k in rows[0]}

"""Load a pinned model and replay the frozen instrument traces offline."""

import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from online.transport import Job

TRACE = Path(__file__).resolve().parents[2] / "online" / "http.jsonl"


def read_trace():
    with TRACE.open(encoding="utf8") as f:
        first = json.loads(next(f))
        cases = []
        for line in f:
            row = json.loads(line)
            if row["policy"] == "whole" and row["load"] in ("high", "burst"):
                cases.append(
                    dict(
                        seed=row["seed"],
                        load=row["load"],
                        keys=[r["key"] for r in row["rows"]],
                        offsets=[r["offset"] for r in row["rows"]],
                    )
                )
    assert len(first["jobs"]) == 19 and len(cases) == 10
    return first, cases


def load(path, first):
    with (Path(path) / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != first["env"]["weights"]:
            raise ValueError("model weights differ from the recorded trace")
    return (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )


def run(engine, items):
    jobs = [Job(**item) for item in items]
    for job in jobs:
        engine.add(job)
    while engine.active:
        engine.step()
    engine.pool.table.check()
    return {j.key: j.tokens for j in jobs}


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf8",
        newline="\n",
    )
    tmp.replace(path)


def warm(engine, method, first, caps=(256, 512, 1792)):
    t = time.perf_counter()
    if method != "original":
        for cap in caps:
            for b in range(1, 5):
                engine.model.prepare(b, cap)
    for keys in (["R07"], ["T12-manual", "R07", "T08", "T01"], ["T01"]):
        jobs = [dict(first["jobs"][k], limit=2) for k in keys]
        out = run(engine, jobs)
        for k in keys:
            if out[k] != first["oracle"][k][:2]:
                raise AssertionError((method, k, out[k], first["oracle"][k][:2]))
    torch.cuda.synchronize()
    return time.perf_counter() - t

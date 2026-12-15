"""Replay the recorded deadlines on a local eager vLLM engine over identical HTTP."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from vllm import EngineArgs, LLMEngine, SamplingParams

from .transport import Server, replay

CONFIG = dict(dtype="float16", max_model_len=2048, max_num_seqs=4,
              max_num_batched_tokens=2048, enable_chunked_prefill=True,
              enable_prefix_caching=False, enforce_eager=True, async_scheduling=False,
              disable_log_stats=True, tensor_parallel_size=1, seed=211,
              gpu_memory_utilization=0.48, kv_cache_memory_bytes=256*1024**2, generation_config="vllm",
              attention_backend="TRITON_ATTN")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Adapter:
    def __init__(self, target, stops):
        self.model = LLMEngine.from_engine_args(EngineArgs(model=str(target.resolve()), **CONFIG))
        self.active = {}
        self.stops = stops

    def free(self):
        return CONFIG["max_num_seqs"]-len(self.active)

    def add(self, job):
        self.active[job.key] = job
        params = SamplingParams(temperature=0, max_tokens=job.limit,
                                stop_token_ids=self.stops, detokenize=False)
        self.model.add_request(job.key, {"prompt_token_ids": job.ids}, params)

    def release(self, key):
        self.model.abort_request([key])
        self.active.pop(key)

    def step(self):
        for r in self.model.step():
            job = self.active[r.request_id]
            ids = r.outputs[0].token_ids
            delta = ids[len(job.tokens):]
            if r.finished and not delta:
                raise RuntimeError("Unexpected empty final event")
            for i, token in enumerate(delta):
                job.tokens.append(token)
                done = r.finished and i+1 == len(delta)
                if done:
                    self.active.pop(job.key)
                job.emit(token, done)


def run(target, source, output, smoke):
    header, *rows = [json.loads(s) for s in source.read_text(encoding="utf8").splitlines()]
    meta = dict(source=digest(source), runner=digest(Path(__file__)), config=CONFIG,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                python=platform.python_version(), platform=platform.system(),
                vllm=version("vllm"), transformers=version("transformers"))
    for field, filename in [("weights", "model.safetensors"), ("tokenizer", "tokenizer.json"),
                            ("template", "tokenizer_config.json")]:
        meta[field] = digest(target/filename)
        if meta[field] != header["env"][field]:
            raise ValueError(field)
    if meta["gpu"] != header["env"]["gpu"]:
        raise ValueError("Use the same GPU as the local engine")
    engine = Adapter(target, header["eos"])
    cases = [r for r in rows if r["policy"] == "whole"]
    warm = [dict(header["jobs"][r["key"]], limit=2) for r in cases[0]["rows"][:2]]
    with Server(engine) as server:
        trial = replay(server.server_address, warm, [0, 15])
    if any("error" in r for r in trial):
        raise RuntimeError(trial)
    print("Warm up complete", flush=True)
    with output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(meta)+"\n")
        for group in (cases[2:3] if smoke else cases):
            inputs = [header["jobs"][r["key"]] for r in group["rows"]]
            with Server(engine) as server:
                batch = replay(server.server_address, inputs, [r["offset"] for r in group["rows"]])
            record = dict(policy="vllm", seed=group["seed"], load=group["load"], rows=batch)
            f.write(json.dumps(record, separators=(",", ":"))+"\n")
            f.flush()
            diff = [r["key"] for r in batch if r["tokens"] != header["oracle"][r["key"]]]
            print(group["seed"], group["load"], "differences", diff, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("target", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path, default=Path(__file__).with_name("http.jsonl"))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    run(args.target, args.source, args.output, args.smoke)

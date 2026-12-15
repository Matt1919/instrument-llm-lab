"""Load the same checkpoint and inputs as the earlier experiments."""
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clock():
    torch.cuda.synchronize()
    return perf_counter_ns()


def load(directory, seed, scripts):
    ref = read(ROOT / "prefix/sweep.json")["env"]
    for name, field in [("model.safetensors", "weights"), ("tokenizer.json", "tokenizer"),
                        ("tokenizer_config.json", "template")]:
        if digest(directory / name) != ref[field]:
            raise ValueError(name)
    if transformers.__version__ != "4.55.4":
        raise ValueError("This experiment uses Transformers 4.55.4 internals")
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    files = ["serving/common.py", "tasks.py", "data/cases.jsonl",
             "experiments/data/fresh.jsonl"] + scripts
    env = dict(seed=seed, torch=torch.__version__, transformers=transformers.__version__,
               gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
               dtype="FP16", python=platform.python_version(), model=ref["model"],
               weights=ref["weights"], tokenizer=ref["tokenizer"], template=ref["template"],
               hashes={name: digest(ROOT / name) for name in files})
    return model, tok, env


def main(run):
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("target", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        data = run(args.target)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write("\n")

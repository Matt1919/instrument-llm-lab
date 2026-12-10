import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

from engine import Engine
from prepare_models import MODELS
from tasks import CASES, ROOT, evaluate, messages


def run(args):
    selected = [x for x in CASES if args.split == "all" or x["split"] == args.split]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.precision}-{'draft' if args.draft else 'solo'}"
    result_file = out/f"{name}.jsonl"
    if result_file.exists():
        raise SystemExit(f"Result already exists: {result_file}. Use an empty directory for a new run.")
    torch.manual_seed(17)
    model = Engine(args.models, args.precision, args.draft)
    source_hashes = {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                     for f in ("engine.py","tasks.py","benchmark.py","data/cases.jsonl")}
    env = {"models":MODELS,"python":platform.python_version(), "os":platform.platform(),
           "packages":{k:importlib.metadata.version(k) for k in
                       ("torch","transformers","accelerate","bitsandbytes","tokenizers")},
           "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
           "driver":subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                             text=True).strip(),
           "precision":args.precision,"draft_precision":"fp16" if args.draft else None,
           "window":args.window,"limit":args.limit,"repeats":args.repeats,"split":args.split,
           "batch":1,"attention":"sdpa","quantized_layers":sum(type(m).__name__=="Linear4bit"
                    for m in model.target.modules()),"source_sha256":source_hashes}
    (out/f"{name}.environment.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    model.generate([{"role":"user","content":"Write a short list of SI units."}],24,args.window)
    with result_file.open("x",encoding="utf-8") as fp:
        for repeat in range(args.repeats):
            cases = selected.copy()
            random.Random(42+repeat).shuffle(cases)
            for case in cases:
                g = model.generate(messages(case),args.limit,args.window)
                answer = model.tokenizer.decode(g.ids,skip_special_tokens=True)
                row = {"id":case["id"], "condition":name,"repeat":repeat,"answer":answer,
                       "score":evaluate(case,answer),**asdict(g)}
                fp.write(json.dumps(row,ensure_ascii=False)+"\n")
                fp.flush()
            print(f"{name}: repeat {repeat+1}/{args.repeats} complete ({len(cases)} cases)",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Warm batch-one CUDA benchmark; one process per configuration.")
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"runs")
    parser.add_argument("--precision",choices=["fp16","nf4"],required=True)
    parser.add_argument("--draft",action="store_true")
    parser.add_argument("--split",choices=["dev","test","all"],default="all")
    parser.add_argument("--window",type=int,default=4)
    parser.add_argument("--limit",type=int,default=128)
    parser.add_argument("--repeats",type=int,default=2)
    run(parser.parse_args())

"""Path-only driver of upstream v0.1.1. Never write to the upstream checkout."""

import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from benchmarks import qwen35_adaptive_paired as b


def snap():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.free,clocks.sm",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


key = sys.argv[1]
assert key in ("q25", "q35")
root = Path.cwd()
b.MODEL = os.environ["GSP_MODEL"] if key == "q25" else str(root / "qwen35")
b.ROOT = root / key
b.ROOT.mkdir(exist_ok=True)
assert not (b.ROOT / "results/qwen35-adaptive-paired/results.json").exists()
meta = {
    "model": b.MODEL,
    "os": platform.platform(),
    "python": sys.version,
    "gpu": snap(),
    "deps": {
        p: md.version(p)
        for p in ("torch", "transformers", "xgrammar", "triton-windows", "tokenizers")
    },
    "sha": subprocess.check_output(
        ["git", "-C", "gsp", "rev-parse", "HEAD"], text=True
    ).strip(),
}
(b.ROOT / "env.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
print(meta)
orig = b.correctness


def verify(model, tok, c, case):
    print("start", case["name"], time.ctime(), snap())
    corr = orig(model, tok, c, case)
    print("checked steps", len(corr))
    return corr


b.correctness = verify
b.main()
print("done", time.ctime(), snap())

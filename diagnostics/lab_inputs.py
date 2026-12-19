"""Load and verify the instrument workload used by both profiling scripts."""

import json
import os
import subprocess
from pathlib import Path

from online.bench import inputs
from serving.common import load


def snap():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,utilization.gpu,memory.free,clocks.sm",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def js(path, data):
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf8")


def init():
    model, tok, env = load(
        Path(os.environ["GSP_MODEL"]),
        211,
        [
            "online/engine.py",
            "serving/runtime.py",
            "online/design.py",
            "online/bench.py",
            "online/transport.py",
        ],
    )
    keys, jobs = inputs(tok)
    with (Path(os.environ["ILAB"]) / "online/http.jsonl").open(encoding="utf8") as f:
        ref = json.loads(next(f))
    assert ref["jobs"] == jobs
    for name, d in env["hashes"].items():
        if name in ref["env"]["hashes"]:
            assert d == ref["env"]["hashes"][name], name
    js(
        "lab-env.json",
        dict(
            env=env,
            source="original offline checkpoint checked by serving.common.load",
            gpu=snap(),
        ),
    )
    print("verified", len(jobs), env["torch"], env["transformers"], snap())
    return model, keys, jobs, ref["oracle"]

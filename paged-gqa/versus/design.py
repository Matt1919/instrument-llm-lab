"""The schedule is shared by both workers and by the CPU audit."""

import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRACE = ROOT / "online/http.jsonl"
BATCHES = {
    "short1": ["T05"],
    "long1": ["R08-manual"],
    "short4": ["T05", "R07", "R06", "T10"],
    "mixed4": ["R08-manual", "T05", "R06", "T10"],
}
ENGINES = ("local", "vllm", "limited")
GRID = (("local", 1), ("vllm", 1), ("vllm", 2), ("local", 2))
SOURCES = (
    "online/transport.py",
    "online/engine.py",
    "online/compare.py",
    "serving/pages.py",
    "serving/runtime.py",
    "paged-gqa/paged_gqa.py",
    "paged-gqa/streaming/backend.py",
    "paged-gqa/streaming/packed.py",
    "paged-gqa/streaming/workload.py",
    "paged-gqa/versus/design.py",
    "paged-gqa/versus/runner.py",
)


def traces(jobs, run):
    short = sorted(k for k in jobs if not k.endswith("-manual"))
    long = sorted(set(jobs) - set(short))
    cases = []
    for seed in range(701, 711):
        rng = random.Random(seed)
        keys = rng.sample(short, 5)
        keys.insert(1, rng.choice(long))
        offsets = [0] + [round(i * 62.5 + rng.uniform(-12, 12), 3) for i in range(1, 6)]
        for load, times in [("high", offsets), ("burst", [0] * 6)]:
            cases.append(dict(seed=seed, keys=keys, load=load, offsets=times))
    random.Random(9200 + run).shuffle(cases)
    return cases


def fixed(run):
    rng = random.Random(2048 + run)
    for rep in range(7):
        for shape in rng.sample(list(BATCHES), len(BATCHES)):
            yield shape, rep

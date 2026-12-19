"""Deterministic follow-up workload. Standard library only."""

import random

METHODS = (
    "original",
    "graph-split",
    "graph-packed-split",
    "graph-packed-single",
    "graph-packed-folded",
)
BATCHES = {
    "mixed": ["T12-manual", "R07", "T08", "T01"],
    "short": ["T05", "R07", "R06", "T10"],
}


def schedules(jobs):
    short = sorted(k for k in jobs if not k.endswith("-manual"))
    long = sorted(set(jobs) - set(short))
    for seed in range(701, 706):
        rng = random.Random(seed)
        keys = rng.sample(short, 5)
        keys.insert(1, rng.choice(long))
        offsets = [0] + [round(i * 62.5 + rng.uniform(-12, 12), 3) for i in range(1, 6)]
        for load, times in [("high", offsets), ("burst", [0] * 6)]:
            yield dict(seed=seed, keys=keys, load=load, offsets=times)

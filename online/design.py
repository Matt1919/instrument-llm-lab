"""Freeze inputs independently of wall time and engine choice."""
import random

SEEDS = list(range(211, 216))
LOADS = {"low": 500, "medium": 1000/6, "high": 62.5, "burst": 0}
POLICIES = ["waves", "whole", "c64", "c128"]


def design(keys):
    for seed in SEEDS:
        rng = random.Random(seed)
        subset = rng.sample(keys, 6)
        subset[1] += "-manual"
        for name, gap in LOADS.items():
            offsets = [0]
            for _ in range(5):
                offsets.append(round(offsets[-1]+gap*rng.uniform(.85, 1.15), 3))
            yield seed, name, subset, offsets, rng.sample(POLICIES, len(POLICIES))

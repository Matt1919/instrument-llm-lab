"""Exploratory follow-up. Probe the first 256 tokens with a fresh process and seed."""
import argparse
import json
from pathlib import Path

import bench

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bench.LENGTHS = (0, 1, 64, 128, 192, 256)
    bench.SEED = 1337
    result = bench.run(args.target)
    result["env"]["driver"] = bench.digest(Path(__file__))
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")

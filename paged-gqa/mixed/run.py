"""Launch one worker using the original harness or the mixed variant."""

import argparse
from pathlib import Path

from versus.runner import execute as control, torch, save, digest


def main(args):
    if args.engine == "mixed":
        from .bench import execute

        execute(args)
    elif args.engine == "local":
        with torch.inference_mode():
            control(args)
    else:
        control(args)
    save(
        args.output / "memory.json",
        dict(
            launcher=digest(Path(__file__)),
            peak_reserved=torch.cuda.max_memory_reserved(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=["local", "mixed", "vllm"], required=True)
    parser.add_argument("--run", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

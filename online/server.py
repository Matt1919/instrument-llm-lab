"""Run a local-only streaming token-ID endpoint for the pinned Qwen2 checkpoint."""
import argparse
from pathlib import Path
from time import sleep

from serving.common import load
from .design import POLICIES
from .engine import Scheduler
from .transport import Server


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("target", type=Path)
    cli.add_argument("--port", type=int, default=8791)
    cli.add_argument("--policy", choices=POLICIES, default="whole")
    args = cli.parse_args()
    model, _, _ = load(args.target, 211, [])
    with Server(Scheduler(model, args.policy), args.port) as server:
        print(f"POST http://127.0.0.1:{args.port}/generate", flush=True)
        try:
            while not server.failure:
                sleep(.2)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

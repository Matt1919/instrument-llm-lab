"""Run the measured worker on loopback with the existing streaming protocol."""

import argparse
from collections import deque
from pathlib import Path

import torch
from online.transport import Server
from streaming.serve import probe
from streaming.workload import load, read_trace

from .engine import Worker


@torch.inference_mode()
def main(args, worker_type=Worker):
    first, _ = read_trace()
    worker = worker_type(load(args.model, first))
    worker.pool.shapes = deque(maxlen=0)
    worker.prepare(first)
    with Server(worker, args.port) as server:
        probe(server, first)
        if args.check:
            print(
                f"{worker_type.__module__} passed invalid request and two-stream replay checks"
            )
            return
        print(
            f"{worker_type.__module__} serving http://127.0.0.1:{server.server_port}/generate",
            flush=True,
        )
        try:
            while not server.halt.wait(0.5):
                if server.failure:
                    raise server.failure
        except KeyboardInterrupt:
            pass


def cli(worker_type=Worker):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args(), worker_type)


if __name__ == "__main__":
    cli()

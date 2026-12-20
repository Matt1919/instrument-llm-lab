"""Loopback endpoint with adaptive prefill and shared graph scratch."""

from mixed.serve import cli
from .engine import Worker

if __name__ == "__main__":
    cli(Worker)

"""Start each cell in a fresh process so peak memory belongs to that configuration."""
import argparse
import subprocess
import sys
from pathlib import Path

from tasks import ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "work/runs")
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()
    for precision, assisted in [("fp16",False),("nf4",True),("nf4",False),("fp16",True)]:
        cmd = [sys.executable, str(ROOT/"benchmark.py"), "--models", str(a.models.resolve()),
               "--output", str(a.output.resolve()), "--precision", precision, "--repeats", str(a.repeats)]
        if assisted:
            cmd.append("--draft")
        subprocess.run(cmd, check=True)

"""Check the archived scores and parity using only the Python standard library."""
import hashlib
import json
import tempfile
from pathlib import Path

from report import MODES, build
from tasks import ROOT

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory=Path(tmp)
        build(ROOT/"results/runs",directory)
        for name in ("demo.json","summary.json"):
            a=json.loads((directory/name).read_text(encoding="utf8"))
            b=json.loads((ROOT/"results"/name).read_text(encoding="utf8"))
            if a!=b:
                raise SystemExit(f"Stale archive: {name}")
    for name in MODES:
        env=json.loads((ROOT/f"results/runs/{name}.environment.json").read_text(encoding="utf8"))
        for path,expected in env["source_sha256"].items():
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:
                raise SystemExit(f"Benchmark input or code changed since {name}: {path}")
    print("All four result files, every recorded field score, both reports and input hashes verified.")

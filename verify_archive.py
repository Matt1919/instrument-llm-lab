"""Check the archived scores and parity using only the Python standard library."""
import hashlib
import json
import re
import tempfile
from pathlib import Path

from report import MODES, build
from tasks import ROOT


def verify_notes():
    archive = ROOT / "results"
    cases = json.loads((archive / "demo.json").read_text(encoding="utf8"))["cases"]
    review = json.loads((archive / "note-review.json").read_text(encoding="utf8"))
    edits = {c["id"]: c for c in cases if c["split"] == "test" and c["kind"] == "record"}
    if review["cases"].keys() != edits.keys():
        raise SystemExit("Reviewed cases differ from the frozen record-edit set")
    for case_id, case in edits.items():
        entries = review["cases"][case_id]
        if set(entries) != {"fp16", "nf4"}:
            raise SystemExit(f"Missing precision in prose review: {case_id}")
        for mode, run in case["runs"].items():
            response = run["answer"].strip()
            fenced = re.fullmatch(r"```json\s*(.*?)\s*```", response, re.DOTALL)
            note = json.loads(fenced[1] if fenced else response)["note_zh"]
            entry = entries[mode.split("-")[0]]
            if entry["note"] != note or entry["rating"] not in review["labels"] or not entry["reason"]:
                raise SystemExit(f"Prose review does not match archived answer: {case_id} {mode}")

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
    verify_notes()
    print("Verified the four GPU runs, field scores, reports, input hashes and reviewed note texts.")

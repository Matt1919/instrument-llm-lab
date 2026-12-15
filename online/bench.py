"""Open-loop HTTP run. Use fresh paths. Set --smoke to exercise the smallest subset."""
import argparse
import json
from pathlib import Path

import torch

from tasks import CASES, messages
from serving.benchmark import reference
from serving.common import load
from serving.runtime import Request
from .design import design, POLICIES
from .engine import Scheduler
from .transport import Server, replay


def inputs(tok):
    test = {q["id"]: q for q in CASES if q["split"] == "test"}
    evidence = "\n".join(dict.fromkeys(
        f"{c['doc']} p.{c['page']} {c['evidence']}" for c in CASES))
    keys = list(dict.fromkeys(k for _, _, subset, _, _ in design(list(test)) for k in subset))
    jobs = {}
    for k in keys:
        q = test[k.removesuffix("-manual")]
        chat = messages(q) if not k.endswith("-manual") else [
            {"role": "system", "content": "请只根据以下仪器资料简短回答问题。\n"+evidence},
            {"role": "user", "content": q["doc"]+" "+q["question"]}]
        ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        jobs[k] = dict(key=k, ids=ids, limit=12)
    return list(test), jobs


@torch.inference_mode()
def run(target, out, smoke):
    scripts = ["serving/"+s+".py" for s in ["pages", "runtime", "benchmark"]]
    scripts += ["online/"+s+".py" for s in ["bench", "transport", "engine", "design"]]
    model, tok, env = load(target, 211, scripts)
    keys, jobs = inputs(tok)
    schedules = list(design(keys))
    if smoke:
        schedules = schedules[2:3]
    stops = model.generation_config.eos_token_id
    eos = set(stops if isinstance(stops, list) else [stops])
    oracle = {k: reference(model, Request(**jobs[k]), eos)
              for k in dict.fromkeys(k for _, _, subset, _, _ in schedules for k in subset)}
    print("Native references", len(oracle), flush=True)
    engines = {p: Scheduler(model, p) for p in POLICIES}
    warm = [dict(jobs[k], limit=2) for k in schedules[0][2][:2]]
    for engine in engines.values():
        with Server(engine) as s:
            rows = replay(s.server_address, warm, [0, 15])
            if any("error" in r for r in rows):
                raise RuntimeError(rows)
    header = dict(env=env, jobs=jobs, oracle=oracle, eos=sorted(eos), smoke=smoke)
    with out.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(header, separators=(",", ":"))+"\n")
        for seed, name, subset, offsets, order in schedules:
            for policy in order:
                with Server(engines[policy]) as s:
                    rows = replay(s.server_address, [jobs[k] for k in subset], offsets)
                f.write(json.dumps(dict(seed=seed, load=name, policy=policy, rows=rows),
                                   separators=(",", ":"))+"\n")
                f.flush()
                errors = [r["key"] for r in rows if "error" in r or r["tokens"] != oracle[r["key"]]]
                print(seed, name, policy, "differences/errors", errors, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Select a fresh output")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    run(args.target, args.output, args.smoke)

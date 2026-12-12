"""FP16 profiling and interleaved paired benchmarks. Never overwrite a prior run."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine import Engine
from tasks import CASES, ROOT, messages, evaluate


def gpu():
    fields = "utilization.gpu,memory.free,temperature.gpu,power.draw,clocks.sm,driver_version"
    values = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                      "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    return dict(zip(fields.split(","), values))


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def dump(file, obj):
    with file.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup(args, out):
    env = json.loads((ROOT / "results/runs/fp16-draft.environment.json").read_text())
    sources = {f: sha(ROOT / f) for f in env["source_sha256"]}
    if sources != env["source_sha256"]:
        raise RuntimeError("Baseline integrity check failed")
    info = dict(start=datetime.now(timezone.utc).isoformat(), stage=args.stage,
                device=torch.cuda.get_device_name(), before=gpu(), cuda=torch.version.cuda,
                python=platform.python_version(), packages={k: importlib.metadata.version(k)
                for k in env["packages"]}, source_hashes=sources, models=env["models"],
                scripts={p.name:sha(p) for p in ROOT.glob("*.py")},
                seed=17, limit=128, batch=1, precision="fp16", attention="sdpa",
                configs=args.configs, repeats=args.repeats, split=args.split)
    dump(out / "env.json", info)
    print("GPU before load", info["before"])
    torch.manual_seed(17)
    e = Engine(args.models, "fp16", True)
    for model in (e.target, e.draft):
        assert all(p.is_cuda and p.dtype == torch.float16 for p in model.parameters())
    return e


def trace(e, case, out):
    from profiled import measure, Meter
    P = torch.profiler
    activities = [P.ProfilerActivity.CPU]
    if P.ProfilerActivity.CUDA in P.supported_activities():
        activities.append(P.ProfilerActivity.CUDA)
    with P.profile(activities=activities, record_shapes=False, with_stack=False) as prof:
        g = measure(e, Meter(trace=True), messages(case), 6, 4)
    data = []
    for a in prof.key_averages():
        data.append(dict(key=a.key, count=a.count, cpu_total_us=a.cpu_time_total,
                         cpu_self_us=a.self_cpu_time_total, device_total_us=a.device_time_total,
                         device_self_us=a.self_device_time_total))
    dump(out / "operators.json", dict(id=case["id"], limit=6, ids=g.ids,
         activities=list(map(str, activities)), ops=data))
    print("Profiler:", len(data), "operators", len(g.ids), "tokens")


def bench(args, e, out):
    draft = e.draft
    archive = {a["id"]:a for a in read(ROOT / "results/runs/fp16-solo.jsonl") if a["repeat"] == 0}
    cases = (read(ROOT / "experiments/baseline/new.jsonl") if args.split == "new" else
             [x for x in CASES if x["split"] == args.split])
    configs = args.configs
    for c in configs:
        e.draft = None if c == "solo" else draft
        generate(e, c, [{"role":"user","content":"Write a short list of SI units."}], 16, False)
    plan = {}
    for case in cases:
        seq = configs.copy()
        random.Random("17-"+case["id"]).shuffle(seq)
        plan[case["id"]] = seq
    with (out / "requests.jsonl").open("x", encoding="utf-8") as fp:
        for rep in range(args.repeats):
            items = cases.copy()
            random.Random(42+rep).shuffle(items)
            for case in items:
                names = plan[case["id"]][::(1 if rep % 2 == 0 else -1)]
                status = gpu()
                stats = []
                for name in names:
                    e.draft = None if name == "solo" else draft
                    g, details = generate(e, name, messages(case), 128, args.stage == "v1")
                    ans = e.tokenizer.decode(g.ids, skip_special_tokens=True)
                    ref = archive.get(case["id"])
                    same = ref is None or (g.ids == ref["ids"] and g.ended == ref["ended"])
                    r = dict(id=case["id"], kind=case["kind"], repeat=rep, config=name,
                             gpu_before_group=status, answer=ans, score=evaluate(case,ans),
                             archived_solo_match=same if ref else None, **asdict(g), **details)
                    fp.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fp.flush()
                    stats.append(f"{name} {len(g.ids)}t {g.latency_ms:.0f}ms" + ("" if same else "!"))
                print(rep, case["id"], " | ".join(stats))
    dump(out / "done.json", dict(end=datetime.now(timezone.utc).isoformat(), gpu=gpu(),
                                   requests=len(cases)*len(configs)*args.repeats))


def generate(e, name, prompt, limit, profile):
    k = 4 if name == "solo" else int(name[1:])
    if profile:
        from profiled import measure, Meter
        m = Meter()
        g = measure(e, m, prompt, limit, k)
        return g, m.results()
    if name.startswith("v"):
        from candidate import optimized
        return optimized(e, prompt, limit, k)
    return e.generate(prompt, limit, k), {}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["v1","ops","v2","v3","confirm","new"])
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--window", type=int, choices=[1,2,4,8], default=4)
    a = p.parse_args()
    a.repeats = 1 if a.stage in ("v1","ops") else 2
    a.split = {"new":"new","confirm":"test"}.get(a.stage,"dev")
    k = str(a.window)
    a.configs = {"v1":["solo","k4"], "ops":["k4"], "v2":["solo","k1","k2","k4","k8"],
                 "v3":["k"+k, "v"+k]}.get(a.stage, list(dict.fromkeys(["solo","k4","k"+k,"v"+k])))
    a.output.mkdir(parents=True, exist_ok=False)
    model = setup(a,a.output)
    if a.stage == "ops":
        model.generate(messages(CASES[0]), 8, 4)
        trace(model, CASES[0], a.output)
    else:
        bench(a,model,a.output)

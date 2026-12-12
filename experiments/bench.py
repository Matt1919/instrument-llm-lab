"""Interleaved batch-one V4–V7 tests on the same Qwen target."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter
from types import SimpleNamespace
import traceback

from engine import Engine, load_model, torch
from replay import GraphModel, Cursor
from tasks import CASES, ROOT, messages, evaluate
from variants import generate, shallow_draft


CONFIGS = ["solo","v2","v4","v5","v6","fixed","v7","solo_graph"]


def time_now():
    return datetime.now(timezone.utc).isoformat()


def gpu():
    keys = "utilization.gpu,memory.free,temperature.gpu,power.draw,clocks.sm,driver_version"
    output = subprocess.check_output(["nvidia-smi","--query-gpu="+keys,
                                      "--format=csv,noheader,nounits"],text=True)
    return dict(zip(keys.split(","), output.strip().splitlines()[0].split(", ")))


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def dump(path,obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False)


def write(f, row):
    f.write(json.dumps(row,ensure_ascii=False)+"\n")
    f.flush()


def check_inputs(directory):
    original=json.loads((ROOT/"baseline/env.json").read_text())
    for name in ["engine.py","tasks.py","data/cases.jsonl"]:
        if sha(ROOT/name) != original["source_hashes"][name]:
            raise ValueError("Original source mismatch: "+name)
    digests={k:sha(directory/k/"model.safetensors") for k in ("target","draft")}
    if digests != json.loads((ROOT/"baseline/model-sha256.json").read_text()):
        raise ValueError("Weights differ from V2")
    return dict(weights=digests, models=original["models"], python=platform.python_version(),
                packages={k:version(k) for k in original["packages"]}, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0),seed=17, limit=128, batch=1, configs=CONFIGS,
                hashes={p.relative_to(ROOT).as_posix():sha(p) for p in
                        [ROOT/x for x in ["bench.py","engine.py","replay.py","variants.py","tasks.py",
                                          "data/cases.jsonl","data/fresh.jsonl","baseline/requests.jsonl"]]})


class Suite:
    def __init__(self, directory):
        torch.manual_seed(17)
        self.engine=Engine(directory,"fp16",True)
        self.target=self.engine.target
        self.draft=self.engine.draft
        self.small=shallow_draft(self.draft)
        self.quant=load_model(directory/"draft","nf4")
        self.nf4_layers=sum(type(m).__name__=="Linear4bit" for m in self.quant.modules())
        assert self.nf4_layers == 168
        assert all(p.is_cuda for model in (self.target,self.draft,self.quant,self.small)
                   for p in model.parameters())
        assert all(p.dtype==torch.float16 for model in (self.target,self.draft,self.small)
                   for p in model.parameters())
        self.gtarget=GraphModel(self.target,False)
        self.gdraft=GraphModel(self.draft,True)

    def info(self):
        models={"target":self.target,"draft":self.draft,"v5":self.quant,"v6":self.small}
        return dict(nf4_layers=self.nf4_layers, resident_mib=torch.cuda.memory_allocated()/2**20,
                    # parameter storage for tied tensors is counted only once within each module
                    parameters={k:sum(t.numel() for t in v.parameters()) for k,v in models.items()
                                if k!="v5"},
                    model_mib={k:v.get_memory_footprint()/2**20 for k,v in models.items()},
                    setup={k:dict(seconds=m.setup_s,extra_mib=m.extra_mib) for k,m in
                           [("target",self.gtarget),("draft",self.gdraft)]},gpu=gpu())

    def sample(self,c,m,limit=128):
        e=self.engine
        e.target=self.target
        e.draft={"solo":None,"v5":self.quant,"v6":self.small}.get(c,self.draft)
        before=(self.gtarget.replays,self.gdraft.replays)
        if c in ["fixed","v7","solo_graph"]:
            self.gtarget.replay=self.gdraft.replay=c!="fixed"
            view=SimpleNamespace(target=self.gtarget,encode=e.encode,eos=e.eos,
                                 draft=self.gdraft if c!="solo_graph" else None)
            result=generate(view,m,limit,1,cache_type=Cursor)
        elif c=="v4":
            result=generate(e,m,limit,1,adaptive=True)
        else:
            result=e.generate(m,limit,1)
        counts=[self.gtarget.replays-before[0],self.gdraft.replays-before[1]]
        if c=="v7":
            assert counts==[len(result.blocks),len(result.blocks)-1]
        elif c=="solo_graph":
            assert counts==[len(result.ids)-int(not result.ended),0]
        else:
            assert counts==[0,0]
        return result,counts

    def record(self,case,c,repeat,status):
        r,counts=self.sample(c,messages(case))
        answer=self.engine.tokenizer.decode(r.ids,skip_special_tokens=True)
        return dict(id=case["id"],kind=case["kind"],config=c,repeat=repeat,
                    before_group=status,replays=counts,answer=answer,
                    score=evaluate(case,answer),**asdict(r))


def same(a,b):
    return a["ids"]==b["ids"] and a["ended"]==b["ended"]


def run(args):
    out=args.output
    env=check_inputs(args.models)
    env.update(start=time_now(),before=gpu(),smoke_only=args.smoke_only,
               restart_on_release=args.restart_on_release)
    dump(out/"env.json",env)
    print("Before loading:",env["before"])
    suite=Suite(args.models)
    info=suite.info()
    print("Setup",info)
    dump(out/"setup.json",info)
    warm=[{"role":"user","content":"List common SI units of electrical measurements."}]
    for name in CONFIGS:
        suite.sample(name,warm,12)
    with (out/"smoke.jsonl").open("x",encoding="utf8") as f:
        for case in (CASES[7],CASES[2]):
            status=gpu()
            rows={}
            for c in CONFIGS:
                row=suite.record(case,c,0,status)
                rows[c]=row
                write(f,row)
                print("smoke",case["id"],c,len(row["ids"]),round(row["latency_ms"]),
                      "same",same(row,rows["solo"]))
            if not same(rows["v7"],rows["fixed"]) or rows["v7"]["blocks"]!=rows["fixed"]["blocks"]:
                raise ValueError("Captured and uncaptured fixed-buffer paths disagree")
    if args.smoke_only:
        return
    low_free=None
    for split,items in [("test",[x for x in CASES if x["split"]=="test"]),
                        ("fresh",read(ROOT/"data/fresh.jsonl"))]:
        plan={}
        for case in items:
            seq=CONFIGS.copy()
            random.Random("V4-V7/"+case["id"]).shuffle(seq)
            plan[case["id"]]=seq
        with (out/(split+".jsonl")).open("x",encoding="utf8") as f:
            for rep in range(2):
                cases=items.copy()
                random.Random(42+rep).shuffle(cases)
                for case in cases:
                    status=gpu()
                    free=int(status["memory.free"])
                    if low_free is None:
                        low_free=free
                    if args.restart_on_release and free-low_free>3000:
                        dump(out/"load-change.json",dict(start_mib=low_free,current_mib=free,
                             split=split,repeat=rep,next_case=case["id"],time=time_now()))
                        print("Partial run preserved. External GPU memory released.")
                        raise SystemExit(23)
                    rows={}
                    for name in plan[case["id"]][::1 if rep==0 else -1]:
                        row=suite.record(case,name,rep,status)
                        rows[name]=row
                        write(f,row)
                    diffs=[c for c in CONFIGS if not same(rows["solo"],rows[c])]
                    print(split,rep,case["id"],"ms",
                          [round(rows[c]["latency_ms"]) for c in CONFIGS],"diff",diffs)
        dump(out/(split+"-done.json"),dict(n=len(items)*2*len(CONFIGS),end=time_now(),gpu=gpu()))
    print("Completed",time_now())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke-only",action="store_true")
    p.add_argument("--restart-on-release",action="store_true")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    try:
        run(a)
    except Exception:
        (a.output/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise

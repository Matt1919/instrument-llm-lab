"""Check both archives before producing the small data file used by Pages."""
import argparse
import hashlib
import json

from analyse import NAMES, ROOT, compute, load, read, same
from tasks import CASES, source

SITE = ROOT.parent
PUBLIC = SITE / "results/paired.json"
COLUMNS = ("tps","median_first_ms","p95_ms","acceptance","exact","requests","tokens","repeat_tps")
PAIRS = ("v7_vs_solo_graph","v7_vs_fixed","v7_vs_v2","v4_vs_v2","v5_vs_v2","v6_vs_v2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(folder):
    env = load(folder/"env.json")
    for name, expected in env["hashes"].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f"{name} differs from the recorded SHA-256")
    assert env["weights"] == load(ROOT/"baseline/model-sha256.json")
    assert env["configs"] == NAMES
    checks = load(folder/"checks.json")
    saved = load(folder/"summary.json")
    for split in ("test", "fresh"):
        assert sha(folder/(split+".jsonl")) == checks[split]["sha256"]
        assert json.loads(json.dumps(compute(folder,split))) == saved[split]
    return env, saved


def profile():
    rows = read(ROOT/"profile/v1/requests.jsonl")
    assisted = [r for r in rows if r["config"]=="k4"]
    phases = {k:sum(r["phases"][k]["wall_ms"] for r in assisted)
              for k in ("draft_prefill","draft_next","draft_resume","verify","crop")}
    assert len(assisted)==12
    return {"draft_ms":sum(v for k,v in phases.items() if k.startswith("draft")),
            "verify_ms":phases["verify"],"crop_ms":phases["crop"],
            "total_ms":sum(x["latency_ms"] for x in assisted),
            "solo_steps_ms":sum(r["phases"]["solo_step"]["wall_ms"] for r in rows if r["config"]=="solo")}


def build():
    for path in ("engine.py","tasks.py","data/cases.jsonl","data/source-urls.json"):
        assert sha(ROOT/path)==sha(SITE/path)
    extra = read(ROOT/"data/fresh.jsonl")
    cases = {c["id"]:c for c in CASES+extra}
    assert len(cases)==44
    english = load(SITE/"data/english.json")
    notes = load(SITE/"results/note-review.json")
    assert english["questions"].keys() == cases.keys()
    assert all(q.strip() for q in english["questions"].values())
    assert english["ratings"].keys() == notes["labels"].keys()
    assert english["reviews"].keys() == notes["cases"].keys()
    for key, entries in notes["cases"].items():
        assert english["reviews"][key].keys() == entries.keys()
        assert all(text.strip() for text in english["reviews"][key].values())
    data = {"profile":profile(),"groups":{},"extra":[],"cases":{}}
    old_rows = {}
    for run in ("paired","retest"):
        folder=ROOT/"runs"/run
        env, saved=check(folder)
        controls = {k:v for k,v in env.items() if k not in ("start","before")}
        if run=="paired":
            original=controls
        else:
            assert original==controls
        group=data["groups"][run]={"gpu":int(env["before"]["utilization.gpu"])}
        for split in ("test","fresh"):
            rows=read(folder/(split+".jsonl"))
            result=saved[split]
            group[split]={"metrics":{c:{k:v[k] for k in COLUMNS} for c,v in result["summary"].items()},
                          "pairs":{key:{k:result["paired"][key][k] for k in ("gain_pct","ci95_pct","faster_requests")}
                                   for key in PAIRS}}
            if run=="paired":
                old_rows[split]=rows
            else:
                for a,b in zip(old_rows[split],rows,strict=True):
                    assert all(a[k]==b[k] for k in ("id","repeat","config","ids","ended","score",
                               "blocks","replays","answer","prompt_tokens"))
            refs={r["id"]:r for r in rows if r["config"]=="solo" and r["repeat"]==0}
            for i,r in refs.items():
                case=cases[i]
                if run=="retest" and split=="fresh":
                    data["extra"].append(dict(case,source=source(case),runs={}))
                entry=data["cases"].setdefault(i,dict(answer=r["answer"],exact=r["score"]["exact"],
                       fields=r["score"]["fields"],tokens=len(r["ids"])))
                entry[run]={}
                for c in NAMES:
                    records=[x for x in rows if x["config"]==c and x["id"]==i]
                    assert len(records)==2 and all(same(x,r) and x["score"]==r["score"] for x in records)
                    assert records[0]["blocks"]==records[1]["blocks"]
                    entry[run][c]=dict(ms=[round(x["latency_ms"],2) for x in records],
                        accepted=records[0]["accepted"],proposed=records[0]["proposed"])
    data["extra"].sort(key=lambda x:x["id"])
    for c in load(SITE/"results/demo.json")["cases"]:
        if c["split"]=="test":
            assert data["cases"][c["id"]]["answer"]==c["runs"]["fp16-solo"]["answer"]
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true",help="Regenerate results/paired.json")
    args=p.parse_args()
    data=build()
    if args.write:
        PUBLIC.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf8")
    if data!=load(PUBLIC):
        raise SystemExit("Browser results need regeneration.")
    print("Verified both 512-request batches, ordering, outputs, draft traces, browser metrics and translation coverage.")

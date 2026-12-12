"""CPU-only report. Inputs contain raw responses, IDs and latency for every condition."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import argparse
import json
import math
import hashlib
import random

from tasks import CASES, ROOT, evaluate


def read(file):
    return [json.loads(s) for s in file.read_text(encoding="utf-8").splitlines()]


def same(a, b):
    return a["ids"] == b["ids"] and a["ended"] == b["ended"]


def rate(rows):
    return 1000 * sum(len(x["ids"]) for x in rows) / sum(x["latency_ms"] for x in rows)


def metrics(rows):
    ms = sorted(x["latency_ms"] for x in rows)
    accepted = sum(x["accepted"] for x in rows)
    proposals = sum(x["proposed"] for x in rows)
    rounds = sum(len(x["blocks"]) for x in rows)
    repeated = sorted(set(x["repeat"] for x in rows))
    res = dict(requests=len(rows), tokens=sum(len(x["ids"]) for x in rows),
               seconds=sum(ms)/1000, tps=rate(rows), p95_ms=ms[math.ceil(len(ms)*.95)-1],
               median_first_ms=median(x["first_ms"] for x in rows),
               accepted=accepted, proposals=proposals, blocks=rounds,
               acceptance=accepted/proposals if proposals else None,
               exact=sum(x["score"]["exact"] for x in rows),
               windows=dict(Counter(str(n) for x in rows for n,a in x["blocks"])),
               replay_counts=[sum(x["replays"][i] for x in rows) for i in (0,1)],
               repeat_tps=[rate([x for x in rows if x["repeat"] == r]) for r in repeated])
    return res


def comparison(ref, alt):
    # Sample cases (all repeats together) instead of treating repeats as independent questions.
    groups = defaultdict(list)
    diffs, block_diffs = [], []
    for a,b in zip(ref,alt,strict=True):
        key=(a["id"],a["repeat"])
        assert key == (b["id"],b["repeat"])
        groups[key[0]].append((a,b))
        if not same(a,b):
            diffs.append(key)
        if a["blocks"] and a["blocks"]!=b["blocks"]:
            block_diffs.append(key)
    pairs = list(groups.values())
    stats = [(sum(len(x["ids"]) for x,y in g), sum(x["latency_ms"] for x,y in g),
              sum(len(y["ids"]) for x,y in g), sum(y["latency_ms"] for x,y in g)) for g in pairs]
    rng = random.Random(20261212)
    samples = []
    for _ in range(3000):
        p,q,r,s = map(sum,zip(*rng.choices(stats,k=len(stats))))
        samples.append((r*q/(p*s)-1)*100)
    samples.sort()
    return dict(gain_pct=100*(rate(alt)/rate(ref)-1), ci95_pct=[samples[74],samples[2924]],
                changed=diffs, block_diffs=block_diffs,
                faster_requests=sum(x["latency_ms"]>y["latency_ms"] for x,y in zip(ref,alt)),
                faster_cases=sum(s<q for p,q,r,s in stats),
                faster_both=sum(all(x["latency_ms"]>y["latency_ms"] for x,y in g) for g in pairs),
                by_round_pct=[100*(rate([x for x in alt if x["repeat"]==rep])/
                              rate([x for x in ref if x["repeat"]==rep])-1)
                              for rep in sorted(set(x["repeat"] for x in ref))])


NAMES=["solo","v2","v4","v5","v6","fixed","v7","solo_graph"]


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def inspect_row(r,case):
    assert r["kind"]==case["kind"] and r["score"]==evaluate(case,r["answer"])
    assert r["latency_ms"]>=r["first_ms"]>0 and (r["ended"] or len(r["ids"])==128)
    assert len(r["ids"])<=128
    assert r["proposed"]==sum(n for n,a in r["blocks"])
    assert r["accepted"]==sum(a for n,a in r["blocks"])
    streak=0
    for n,a in r["blocks"]:
        cap=2 if r["config"]=="v4" and streak>=2 else 1
        assert 0<=a<=n<=cap
        streak=streak+1 if n==a else 0
    count=len(r["blocks"])
    if r["config"]=="v7":
        assert r["replays"]==[count,count-1]
    elif r["config"]=="solo_graph":
        assert r["replays"]==[len(r["ids"])-int(not r["ended"]),0]
    else:
        assert r["replays"]==[0,0]
    if r["config"] in ("solo","solo_graph"):
        assert not count
    else:
        assert count


def compute(directory,split):
    rows=read(directory/(split+".jsonl"))
    cases={c["id"]:c for c in (CASES if split=="test" else read(ROOT/"data/fresh.jsonl"))
           if c["split"]==split}
    assert len(rows)==len(cases)*len(NAMES)*2==load(directory/(split+"-done.json"))["n"]
    for r in rows:
        inspect_row(r,cases[r["id"]])
    groups=defaultdict(list)
    for r in rows:
        groups[r["id"],r["repeat"]].append(r["config"])
    for cid in cases:
        assert sorted(groups[cid,0])==sorted(NAMES)
        assert groups[cid,1]==groups[cid,0][::-1]
    data={c:sorted([r for r in rows if r["config"]==c], key=lambda r:(r["id"],r["repeat"])) for c in NAMES}
    baseline={(r["id"],r["repeat"],r["config"]):r for r in read(ROOT/"baseline/requests.jsonl")}
    historic={c:sum(not same(r,baseline[r["id"],r["repeat"],"k1" if c=="v2" else "solo"])
                    for r in data[c]) for c in NAMES} if split=="test" else {}
    summary={c:metrics(data[c]) for c in NAMES}
    pairs={}
    for a,b in ([("solo",c) for c in NAMES if c!="solo"]+
                [("v2",c) for c in NAMES[2:]]+[("fixed","v7"),("solo_graph","v7")]):
        pairs[b+"_vs_"+a]=comparison(data[a],data[b])
    diff=[]
    for c in NAMES[1:]:
        for ref,x in zip(data["solo"],data[c]):
            if not same(ref,x):
                p=next((i for i,(u,v) in enumerate(zip(ref["ids"],x["ids"])) if u!=v),
                       min(len(ref["ids"]),len(x["ids"])))
                diff.append(dict(id=x["id"],repeat=x["repeat"],config=c,first_difference=p,
                                 solo=ref["answer"],other=x["answer"]))
    by_kind={kind:{c:metrics([x for x in items if x["kind"]==kind])
                    for c,items in data.items()} for kind in sorted({r["kind"] for r in rows})}
    free=[int(r["before_group"]["memory.free"]) for r in rows]
    return dict(summary=summary,paired=pairs,by_kind=by_kind,output_changes=diff,
                archive_changes=historic,raw_requests=len(rows),gpu_free_range=[min(free),max(free)])


def main(directory):
    env=load(directory/"env.json")
    assert env["weights"]==load(ROOT/"baseline/model-sha256.json")
    for name,h in env["hashes"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    assert env["configs"]==NAMES
    setup=load(directory/"setup.json")
    assert setup["nf4_layers"]==168 and setup["parameters"]["v6"]<setup["parameters"]["draft"]
    fresh=read(ROOT/"data/fresh.jsonl")
    all_cases=CASES+fresh+read(ROOT/"baseline/new.jsonl")
    assert len({c["question"] for c in all_cases})==len(all_cases)
    refs={c["id"]:c for c in CASES}
    assert all(refs[x["source_card"]]["evidence"]==x["evidence"] for x in fresh)
    output={}
    for split in ("test","fresh"):
        obj=compute(directory,split)
        output[split]=obj
        print(split,obj["raw_requests"],"requests",len(obj["output_changes"]),"different",obj["gpu_free_range"])
        for c,m in obj["summary"].items():
            print(c, "%.3f tok/s | %.1f p95 ms | %.1f%% accepted | %d exact"%
                  (m["tps"],m["p95_ms"],100*(m["acceptance"] or 0),m["exact"]))
        for k,p in obj["paired"].items():
            print(k,"%.2f%% [%.2f,%.2f]"%(p["gain_pct"],*p["ci95_pct"]),len(p["changed"]),"changed")
    output["stable"]={}
    for key,t in output["test"]["paired"].items():
        f=output["fresh"]["paired"][key]
        alt=key.split("_vs_")[0]
        parity=all(not output[s]["paired"][alt+"_vs_solo"]["changed"] for s in ("test","fresh"))
        output["stable"][key]=bool(parity and not t["changed"] and not f["changed"] and
                                  min(t["by_round_pct"])>0 and t["ci95_pct"][0]>0 and f["gain_pct"]>0)
    (directory/"summary.json").write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    main(p.parse_args().directory)

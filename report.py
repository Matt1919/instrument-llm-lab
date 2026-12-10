"""Build a small browser dataset and a reproducible summary from the raw GPU runs."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from tasks import CASES, ROOT, evaluate, source

MODES=("fp16-solo","fp16-draft","nf4-solo","nf4-draft")


def summary(rows):
    def percentile(values, fraction):
        vals=sorted(values)
        index=(len(vals)-1)*fraction
        low=int(index)
        return vals[low]+(vals[min(len(vals)-1,low+1)]-vals[low])*(index-low)
    primary=[r for r in rows if r["repeat"]==0]
    proposed=sum(r["proposed"] for r in rows)
    return {"n_cases":len(primary),"measured_requests":len(rows),
            "exact":sum(r["score"]["exact"] for r in primary),
            "fields_correct":sum(sum(r["score"]["fields"].values()) for r in primary),
            "fields_total":sum(len(r["score"]["fields"]) for r in primary),
            "median_ms":round(median(r["latency_ms"] for r in rows),1),
            "p95_ms":round(percentile([r["latency_ms"] for r in rows],.95),1),
            "median_first_ms":round(median(r["first_ms"] for r in rows),1),
            "output_tokens_per_s":round(sum(len(r["ids"]) for r in rows)*1000/sum(r["latency_ms"] for r in rows),1),
            "peak_MiB":round(max(r["peak_mib"] for r in rows),1),
            "draft_accept_pct":round(100*sum(r["accepted"] for r in rows)/proposed,1) if proposed else None,
            "length_stops":sum(not r["ended"] for r in primary)}


def build(raw, out):
    cases={c["id"]:c for c in CASES}
    rows={}
    for mode in MODES:
        records=[json.loads(s) for s in (raw/f"{mode}.jsonl").read_text(encoding="utf8").splitlines()]
        env=json.loads((raw/f"{mode}.environment.json").read_text(encoding="utf8"))
        expected={(i,r) for i in cases for r in range(env["repeats"])}
        counts=Counter((r["id"],r["repeat"]) for r in records)
        if set(counts)!=expected or max(counts.values())!=1:
            raise ValueError(f"Missing or duplicate rows: {mode}")
        for r in records:
            if r["condition"]!=mode or evaluate(cases[r["id"]],r["answer"])!=r["score"]:
                raise ValueError(f"Cannot replay score: {r['id']}")
        rows[mode]=records
    groups={"dev":lambda c:c["split"]=="dev","test":lambda c:c["split"]=="test",
            "unseen_vendor":lambda c:c["vendor"]=="R&S",
            "test_short":lambda c:c["split"]=="test" and c["kind"]!="record",
            "test_edit":lambda c:c["split"]=="test" and c["kind"]=="record"}
    agg={g:{m:summary([r for r in rows[m] if pred(cases[r["id"]])]) for m in MODES}
         for g,pred in groups.items()}
    pairs={}
    for prec in ("fp16","nf4"):
        solo={(r["id"],r["repeat"]):r for r in rows[prec+"-solo"]}
        diffs=[]
        for r in rows[prec+"-draft"]:
            ref=solo[r["id"],r["repeat"]]
            if r["ids"]!=ref["ids"] or r["ended"]!=ref["ended"]:
                a,b=r["ids"],ref["ids"]
                pos=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
                diffs.append({"id":r["id"],"repeat":r["repeat"],"position":pos,
                              "draft_token":a[pos:pos+1],"solo_token":b[pos:pos+1]})
        pairs[prec]={"total_pairs":len(solo),"different":diffs,
                     "test_identical":sum(c["split"]=="test" for c in CASES)-
                         sum(cases[d["id"]]["split"]=="test" and d["repeat"]==0 for d in diffs)}
    data={"summary":agg,"parity":pairs,"cases":[]}
    for c in CASES:
        samples={}
        for m in MODES:
            both=sorted((r for r in rows[m] if r["id"]==c["id"]),key=lambda r:r["repeat"])
            r=both[0]
            samples[m]={"answer":r["answer"],"exact":r["score"]["exact"],"fields":r["score"]["fields"],
                        "latency_ms":round(median(x["latency_ms"] for x in both)),"repeats":len(both),
                        "output_tokens":len(r["ids"]),"accepted":r["accepted"],"proposed":r["proposed"]}
        data["cases"].append({**c,"source":source(c),"runs":samples})
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps({"groups":agg,"parity":pairs},indent=2),encoding="utf8")
    (out/"demo.json").write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")),encoding="utf8")
    print(json.dumps(agg["test"],indent=2))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,default=ROOT/"results/runs")
    p.add_argument("--out",type=Path,default=ROOT/"results")
    a=p.parse_args()
    build(a.raw,a.out)

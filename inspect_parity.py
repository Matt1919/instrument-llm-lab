"""Replay the first divergent pair per precision, recording each path's logits at the split."""
import argparse
import gc
import json
from pathlib import Path

import torch

from engine import Engine
from tasks import CASES, ROOT, messages


def probe(directory, raw, out):
    cases={c["id"]:c for c in CASES}
    result=[]
    for precision in ("fp16","nf4"):
        def read(mode):
            return {r["id"]:r for r in map(json.loads,(raw/f"{precision}-{mode}.jsonl").read_text(
                encoding="utf8").splitlines()) if r["repeat"]==0}
        solo, draft=read("solo"),read("draft")
        key=next((k for k in sorted(solo) if solo[k]["ids"]!=draft[k]["ids"]),None)
        if key is None:
            continue
        a,b=solo[key]["ids"],draft[key]["ids"]
        index=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        if index==min(len(a),len(b)):
            result.append({"precision":precision,"id":key,"prefix_tokens":index,"reason":"stop/length difference"})
            continue
        record={"precision":precision,"id":key,"prefix_tokens":index,"tokens":[a[index],b[index]]}
        for assisted in (False,True):
            engine=Engine(directory,precision,assisted)
            snapshots=[]
            def capture(module, args, output):
                logits=output.logits[0]
                if not snapshots: logits=logits[-1:]
                snapshots.append(logits[:,record["tokens"]].float().detach().cpu().tolist())
            hook=engine.target.register_forward_hook(capture)
            trace=engine.generate(messages(cases[key]),128,4)
            hook.remove()
            if assisted:
                pos=0
                for blk,(k,accepted) in enumerate(trace.blocks):
                    if pos<=index<=pos+accepted:
                        offset=index-pos
                        # First prediction precedes the initial verification block.
                        if blk==0 and offset==0:
                            scores=snapshots[0][0]
                        else:
                            scores=snapshots[blk+1][offset-int(blk==0)]
                        break
                    pos+=accepted+1
            else:
                scores=snapshots[index][0]
            mode="draft" if assisted else "solo"
            record[mode]={"logits_in_token_order":scores,"margin_solo_minus_draft":scores[0]-scores[1],
                          "reproduced_sequence":trace.ids==(b if assisted else a)}
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        result.append(record)
    out.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--raw",type=Path,default=ROOT/"results/runs")
    p.add_argument("--out",type=Path,default=ROOT/"results/parity-probes.json")
    a=p.parse_args()
    probe(a.models,a.raw,a.out)

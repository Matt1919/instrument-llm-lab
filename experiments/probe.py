"""Resource-light engineering checks on the 0.5B draft, separate from the benchmark."""
import argparse
import json
from pathlib import Path
from engine import load_model, torch, DynamicCache
from replay import Cursor, GraphModel
from variants import shallow_draft


@torch.inference_mode()
def main(path):
    draft=load_model(path/"draft","fp16")
    small=shallow_draft(draft)
    quant=load_model(path/"draft","nf4")
    layers=sum(type(m).__name__=="Linear4bit" for m in quant.modules())
    assert layers>0
    print("NF4 layers",layers,"shallow draft parameters",sum(p.numel() for p in small.parameters()))
    for model in [small,quant]:
        out=model(torch.tensor([[124,22,19]],device="cuda"))
        assert torch.isfinite(out.logits).all()
    for is_draft in (True,False):
        graph=GraphModel(draft,is_draft)
        print("Captured",is_draft,graph.setup_s,graph.extra_mib)
        for n in (15,39,12):
            prompt=torch.arange(10,10+n,device="cuda")[None,:]
            sequences=[[14,50],[22],[1024,19],[6,9]]
            def decode(mode):
                cache=DynamicCache() if mode=="native" else Cursor()
                model=draft if mode=="native" else graph
                graph.replay=mode=="graph"
                collected=[]
                for i,ids in enumerate([prompt]+[torch.tensor([s],device="cuda") for s in sequences]):
                    out=model(ids,past_key_values=cache,logits_to_keep=int(is_draft))
                    collected.append(out.logits.argmax(-1).tolist())
                    if i==1:
                        cache.crop(n+1)
                return collected
            base=decode("native")
            eager=decode("fixed")
            replay=decode("graph")
            assert replay==eager, (n,eager,replay)
            print("Prompt",n,"same native top-1",base==replay)
        assert graph.replays==12
    print("PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path)
    main(p.parse_args().models)

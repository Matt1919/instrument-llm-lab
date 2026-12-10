"""Audit packed NF4 codes and test input-channel scaling on three Q projections."""
import argparse
import hashlib
import json
from pathlib import Path

import bitsandbytes as bnb
import torch
from pypdf import PdfReader
from transformers import AutoTokenizer

from engine import load_model
from tasks import CASES, ROOT, messages

MANUAL_SHA = "837f727ea1be86ee84910e462904957cc55d80fde7cf27b106b0eeacd645bcca"
LEVELS = [-1.,-.6961928,-.52507305,-.39491749,-.28444138,-.18477343,-.09105004,
          0.,.07958030,.16093020,.24611230,.33791524,.44070983,.562617,.72295684,1.]


def pack_nf4(weight):
    """64 weights share one absmax; the earlier code occupies the high nibble."""
    blocks = weight.float().reshape(-1,64)
    scale = blocks.abs().amax(dim=1,keepdim=True)
    levels = weight.new_tensor(LEVELS,dtype=torch.float32)
    cuts = (levels[1:]+levels[:-1])*0.5
    codes = torch.bucketize(blocks/scale.clamp_min(1e-30),cuts).to(torch.uint8)
    return (codes[:,::2]<<4) | codes[:,1::2], scale


def unpack_nf4(packed, scale, shape):
    high, low = packed>>4, packed & 15
    codes = torch.stack([high,low],dim=-1).reshape(-1,64).long()
    return (scale*scale.new_tensor(LEVELS)[codes]).reshape(shape)


def channel_scale(stats, alpha):
    scale = stats.clamp_min(1e-5).pow(alpha)
    return scale / (scale.max()*scale.min()).sqrt()


@torch.inference_mode()
def audit(model_dir, pdf, output):
    if hashlib.sha256(pdf.read_bytes()).hexdigest()!=MANUAL_SHA:
        raise ValueError("Calibration pages are defined for the pinned PDF. See data/source-urls.json.")
    pages = PdfReader(pdf).pages
    tok = AutoTokenizer.from_pretrained(model_dir/"target",local_files_only=True)
    model = load_model(model_dir/"target","fp16")
    # Use measurements from the start, middle and end of the target.
    layers = [0,len(model.model.layers)//2,len(model.model.layers)-1]
    xs = {i:[] for i in layers}
    def capture(i):
        def hook(module, args):
            xs[i].append(args[0][0].detach().float())
        return hook
    hooks = [model.model.layers[i].self_attn.q_proj.register_forward_pre_hook(capture(i)) for i in layers]
    # 32 distinct manual pages, no benchmark sources in this section.
    for n in range(503,535):
        text = " ".join((pages[n-1].extract_text() or "").split())
        ids = tok.encode(text,return_tensors="pt",truncation=True,max_length=96).cuda()
        if ids.numel()<5:
            raise ValueError(f"Empty calibration passage at PDF page {n}")
        model(ids,use_cache=False,logits_to_keep=1)
    calibration = {i:torch.cat(xs[i]) for i in layers}
    for x in xs.values():
        x.clear()
    for case in CASES:
        if case["split"]=="dev":
            ids = tok.apply_chat_template(messages(case),tokenize=True,return_tensors="pt",add_generation_prompt=True)
            model(ids.cuda(),use_cache=False,logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    dev = {i:torch.cat(xs[i]) for i in layers}
    rows=[]
    for i in layers:
        w = model.model.layers[i].self_attn.q_proj.weight[:64].contiguous()
        codes,scales=pack_nf4(w)
        lib, state=bnb.functional.quantize_4bit(w,blocksize=64,quant_type="nf4",compress_statistics=False)
        ref=unpack_nf4(codes,scales,w.shape)
        decoded=bnb.functional.dequantize_4bit(lib,state).float()
        stats=calibration[i].abs().mean(0)
        def error(x,approx):
            out=x@w.float().T
            return float(((x@approx.T-out).square().sum()/out.square().sum()).item())
        trials=[]
        for alpha in (0.,.25,.5,.75,1.):
            s=channel_scale(stats,alpha)
            packed,scale=pack_nf4(w.float()*s)
            approx=unpack_nf4(packed,scale,w.shape)/s
            trials.append({"alpha":alpha,"cal_relative_mse":error(calibration[i],approx),
                           "dev_relative_mse":error(dev[i],approx)})
        pick=min(trials,key=lambda t:t["cal_relative_mse"])
        rows.append({"layer":i,"output_rows":64,"weights":w.numel(),"packed_bytes":codes.numel(),
                     "scale_bytes":scales.numel()*scales.element_size(),
                     "matching_code_bytes_pct":float((codes.flatten()==lib.flatten()).float().mean()*100),
                     "max_decode_difference":float((ref-decoded).abs().max()),
                     "selected_alpha":pick["alpha"],"trials":trials})
    data={"source":"K_MAN","pages_1_based":[503,534],"source_sha256":MANUAL_SHA,
          "calibration_tokens":len(calibration[0]),"dev_tokens":len(dev[0]),
          "weights_scope":"first 64 output rows of Q projection in three target layers",
          "baseline":"0.0","results":rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--manual",type=Path,required=True)
    p.add_argument("--output",type=Path,default=ROOT/"results/quant-audit.json")
    args=p.parse_args()
    audit(args.models,args.manual,args.output)

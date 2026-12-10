import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from tasks import ROOT

def plot(summary,output):
    records=json.loads(summary.read_text(encoding="utf8"))["groups"]["test"]
    modes=["fp16-solo","fp16-draft","nf4-solo","nf4-draft"]
    labels=["FP16","FP16 + draft","NF4","NF4 + draft"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.1),layout="constrained")
    colors=["#344e62","#7294a7","#106e63","#6aa99e"]
    for ax,metric,title,unit in zip(axes,["median_ms","peak_MiB","exact"],
       ["Median request","Peak allocated GPU memory","Exact structured answers"],["s","GiB","/ 24"]):
        vals=[records[m][metric] for m in modes]
        if metric=="median_ms": vals=[v/1000 for v in vals]
        if metric=="peak_MiB": vals=[v/1024 for v in vals]
        ax.barh(labels,vals,color=colors,height=.56)
        ax.invert_yaxis()
        ax.set_xlim(0,(24 if metric=="exact" else max(vals))*1.3)
        for i,v in enumerate(vals):
            txt=f"{v} {unit}" if metric=="exact" else f"{v:.2f} {unit}"
            ax.text(v,i,"  "+txt,va="center",fontsize=9)
        ax.set_title(title,fontsize=12,loc="left",pad=13)
        ax.tick_params(length=0)
        ax.xaxis.set_visible(False)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.suptitle("Qwen2.5-1.5B  /  RTX 5070  /  24 frozen instrument questions",fontsize=14)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=165,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--summary",type=Path,default=ROOT/"results/summary.json")
    p.add_argument("--output",type=Path,default=ROOT/"figures/benchmark.png")
    a=p.parse_args()
    plot(a.summary,a.output)

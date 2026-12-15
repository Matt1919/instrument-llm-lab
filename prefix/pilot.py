"""Compare uncached and warm-prefix model time to a greedy first token.
All held-out questions, batch 1, five paired rounds after warm-up. No server or network.
Usage: python prefix_bench.py MODEL_DIRECTORY cases.jsonl
"""
import argparse, hashlib, json, platform, statistics, time
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("cases", type=Path)
args = parser.parse_args()
torch.manual_seed(42)
assert torch.cuda.is_available()
tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()
cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines()]
questions = [x for x in cases if x['split'] != 'dev']
# All requests use the same reference document, containing evidence only, no gold answers.
reference = '\n'.join(dict.fromkeys(x['doc']+' p.'+str(x['page'])+' '+x['evidence'] for x in cases))
def prompt(x):
    return tok.apply_chat_template([
        {"role":"system","content":"请只根据以下仪器资料简短回答问题。\n"+reference},
        {"role":"user","content":x['doc']+' '+x['question']}],
        tokenize=True, add_generation_prompt=True)
prompts = [prompt(x) for x in questions]
n = next(i for i,col in enumerate(zip(*prompts)) if len(set(col)) != 1)
inputs = [torch.tensor([v],device="cuda") for v in prompts]
tails = [x[:,n:] for x in inputs]
@torch.inference_mode()
def benchmark():
    shared = DynamicCache()
    model(input_ids=inputs[0][:,:n],past_key_values=shared,use_cache=True,logits_to_keep=1)
    def trial(i,hit):
        cache=shared if hit else DynamicCache()
        x=tails[i] if hit else inputs[i]
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        scores=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1).logits
        pred=scores[0,-1].argmax().item()
        torch.cuda.synchronize()
        ms=(time.perf_counter_ns()-start)/1e6
        if hit:
            cache.crop(n)
            assert cache.get_seq_length()==n
        return dict(ms=ms,token=pred)
    for i in range(5):
        trial(i,False)
        trial(i,True)
    data=[]
    for r in range(5):
        for i,q in enumerate(questions):
            row=dict(round=r+1,id=q['id'],length=len(prompts[i]))
            for hit in ([False,True] if (i+r)%2==0 else [True,False]):
                row['warm' if hit else 'full']=trial(i,hit)
            data.append(row)
    return data
rows=benchmark()
full,warm=[statistics.median(row[path]['ms'] for row in rows) for path in ('full','warm')]
summary=dict(model='Qwen2.5-1.5B-Instruct',gpu=torch.cuda.get_device_name(),torch=torch.__version__,
    transformers=transformers.__version__,python=platform.python_version(),attention='sdpa',dtype='FP16',
    prefix_tokens=n,questions=len(questions),pairs=len(rows),rounds=5,full_median_ms=full,warm_median_ms=warm,
    reduction_pct=100*(1-warm/full),matching_first_tokens=sum(x['full']['token']==x['warm']['token'] for x in rows),
    cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest())
print(json.dumps(summary,indent=2))
Path('results.json').write_text(json.dumps(dict(summary=summary,results=rows),indent=2),encoding='utf-8')

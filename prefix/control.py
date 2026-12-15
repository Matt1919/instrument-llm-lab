"""Exploratory control for the one-token discontinuity, Transformers 4.55.4."""
import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import masking_utils
from bench import (ROOT, AutoModelForCausalLM, AutoTokenizer, DynamicCache,
                   clock, digest, records, transformers)

ARMS = ["full", "explicit", "one", "partial", "long"]
SEED = 2026


@torch.inference_mode()
def run(directory):
    if transformers.__version__ != "4.55.4":
        raise ValueError("This control uses the pinned Transformers mask helper")
    source = json.loads((ROOT / "prefix/sweep.json").read_text())["env"]
    for name, field in [("model.safetensors", "weights"), ("tokenizer.json", "tokenizer"),
                        ("tokenizer_config.json", "template")]:
        if digest(directory / name) != source[field]:
            raise ValueError(name)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    cards = records(ROOT / "data/cases.jsonl")
    cases = [q for q in cards if q["split"] == "test"]
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    reference = "\n".join(dict.fromkeys(
        f"{c['doc']} p.{c['page']} {c['evidence']}" for c in cards))
    inputs = {q["id"]: tokenizer.apply_chat_template([
        {"role": "system", "content": "请只根据以下仪器资料简短回答问题。\n" + reference},
        {"role": "user", "content": q["doc"] + " " + q["question"]}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
        for q in cases}
    prefix = next(iter(inputs.values()))
    assert all(torch.equal(ids[:, :1692], prefix[:, :1692]) for ids in inputs.values())
    sizes = dict(full=0, explicit=0, one=1, partial=256, long=1692)
    caches = {}
    for name, n in sizes.items():
        if n:
            caches[name] = DynamicCache()
            model(input_ids=prefix[:, :n], past_key_values=caches[name],
                  use_cache=True, logits_to_keep=1)

    original = masking_utils._ignore_causal_mask_sdpa
    seen = []

    def ignore(*args, **kwargs):
        skip = False if force_mask else original(*args, **kwargs)
        seen.append(bool(skip))
        return skip

    def trial(key, name):
        nonlocal force_mask
        force_mask = name == "explicit"
        seen.clear()
        n = sizes[name]
        ids = inputs[key][:, n:]
        cache = caches[name] if n else DynamicCache()
        start = clock()
        logits = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        token = logits[0, -1].argmax().item()
        ms = (clock() - start) / 1e6
        if n:
            cache.crop(n)
            assert cache.get_seq_length() == n
        if seen != [name == "full"]:
            raise RuntimeError(f"Unexpected mask decision {seen} for {name}")
        return dict(name=name, ms=ms, token=token, skipped_mask=seen[0])

    rows = []
    force_mask = False
    with patch.object(masking_utils, "_ignore_causal_mask_sdpa", ignore):
        for q in cases[:5]:
            for name in ARMS:
                trial(q["id"], name)
        for r in range(1, 4):
            for q in rng.sample(cases, len(cases)):
                key = q["id"]
                rows.append(dict(id=key, round=r, length=inputs[key].shape[1],
                                 arms=[trial(key, a) for a in rng.sample(ARMS, len(ARMS))]))
            print(f"Control pass {r}/3 complete", flush=True)
    return dict(seed=SEED, sizes=sizes, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                transformers=transformers.__version__, runner=digest(Path(__file__)),
                cases=digest(ROOT / "data/cases.jsonl"), weights=source["weights"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = run(args.target)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")

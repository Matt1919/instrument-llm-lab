"""Single-stream GPU prefix experiment. Write to a new path outside the archive."""
import argparse
import hashlib
import json
import platform
import random
from pathlib import Path
from time import perf_counter_ns

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (0, 256, 848, 1280, 1692)
SEED = 42


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def clock():
    torch.cuda.synchronize()
    return perf_counter_ns()


@torch.inference_mode()
def run(directory):
    cases_path = ROOT / "data/cases.jsonl"
    extra_path = ROOT / "experiments/data/fresh.jsonl"
    cards = records(cases_path)
    main = [q for q in cards if q["split"] == "test"]
    follow = records(extra_path)
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    weights = digest(directory / "model.safetensors")
    expected = json.loads((ROOT / "experiments/runs/retest/env.json").read_text())
    if weights != expected["weights"]["target"]:
        raise ValueError("Use the pinned target from prepare_models.py")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="sdpa").to("cuda").eval()
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.add(tokenizer.eos_token_id)
    reference = "\n".join(dict.fromkeys(
        f"{c['doc']} p.{c['page']} {c['evidence']}" for c in cards))
    prompts = {}
    for q in main + follow:
        prompts[q["id"]] = tokenizer.apply_chat_template([
            {"role": "system", "content": "请只根据以下仪器资料简短回答问题。\n" + reference},
            {"role": "user", "content": q["doc"] + " " + q["question"]}],
            tokenize=True, add_generation_prompt=True)
    longest = max(LENGTHS)
    base = next(iter(prompts.values()))[:longest]
    if any(ids[:longest] != base or len(ids) <= longest for ids in prompts.values()):
        raise ValueError("Unshared prefix or empty suffix")
    inputs = {key: torch.tensor([ids], device="cuda") for key, ids in prompts.items()}
    prefix = next(iter(inputs.values()))
    cfg = model.config
    bytes_per_token = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads
                       * (cfg.hidden_size // cfg.num_attention_heads) * 2)
    env = dict(model=expected["models"]["target"], weights=weights,
               gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               transformers=transformers.__version__, python=platform.python_version(),
               dtype="FP16", attention="sdpa", batch=1, seed=SEED,
               kv_bytes_per_token=bytes_per_token, eos=sorted(stops),
               cases=digest(cases_path), followups=digest(extra_path),
               runner=digest(Path(__file__)), tokenizer=digest(directory / "tokenizer.json"),
               template=digest(directory / "tokenizer_config.json"),
               prompt_sha256=hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest())

    def step(ids, cache):
        return model(input_ids=ids, past_key_values=cache, use_cache=True,
                     logits_to_keep=1).logits

    def prepare(n):
        cache = DynamicCache()
        ids = prefix[:, :n]
        start = clock()
        step(ids, cache)
        elapsed = (clock() - start) / 1e6
        assert cache.get_seq_length() == n
        return cache, elapsed

    caches = {}
    setup = {n: [] for n in LENGTHS if n}
    for n in setup:
        caches[n], _ = prepare(n)
    for _ in range(5):
        for n in rng.sample(list(setup), len(setup)):
            caches[n], ms = prepare(n)
            setup[n].append(ms)

    def first(key, n, limit=1):
        cache = caches[n] if n else DynamicCache()
        ids = inputs[key][:, n:]
        start = clock()
        token = step(ids, cache)[0, -1].argmax().item()
        ms = (clock() - start) / 1e6
        out = [token]
        while len(out) < limit and token not in stops:
            ids = torch.tensor([[token]], device="cuda")
            token = step(ids, cache)[0, -1].argmax().item()
            out.append(token)
        if n:
            cache.crop(n)
            assert cache.get_seq_length() == n
        return ms, out

    for q in main[:5]:
        for n in LENGTHS:
            first(q["id"], n)
    rows = []
    for r in range(1, 4):
        for q in rng.sample(main, len(main)):
            key = q["id"]
            measurements = []
            for n in rng.sample(LENGTHS, len(LENGTHS)):
                ms, tokens = first(key, n)
                measurements.append(dict(prefix=n, ms=ms, token=tokens[0]))
            rows.append(dict(id=key, length=len(prompts[key]), round=r, arms=measurements))
        print(f"Timing pass {r}/3 complete", flush=True)
    audit = []
    for q in follow:
        key = q["id"]
        audit.append(dict(id=key, length=len(prompts[key]),
                          outputs={n: first(key, n, 16)[1] for n in LENGTHS}))
        print(f"Greedy check {key} complete", flush=True)
    return dict(env=env, setup=setup, rows=rows, audit=audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = run(args.target)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, separators=(",", ":"))
        f.write("\n")

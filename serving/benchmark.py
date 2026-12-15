"""Burst replay with the production checkpoint, no network or HTTP server."""
import json
import random

from transformers import DynamicCache

from tasks import CASES, messages
from .common import ROOT, load, main
from .runtime import Executor, Request

POLICIES = dict(serial=(1, 512, False), waves=(4, 512, False),
                continuous=(4, 512, True), paged=(4, 16, True))


def reference(model, query, eos):
    import torch
    cache = DynamicCache()
    tokens = []
    ids = query.ids
    for _ in range(query.limit):
        out = model(input_ids=torch.tensor([ids], device=model.device), use_cache=True,
                    past_key_values=cache, logits_to_keep=1)
        token = out.logits[0, -1].argmax().item()
        tokens.append(token)
        if token in eos:
            break
        ids = [token]
    return tokens


def run(directory):
    model, tok, env = load(directory, 97, ["serving/pages.py", "serving/runtime.py",
                                          "serving/benchmark.py"])
    rng = random.Random(env["seed"])
    fresh = [json.loads(r) for r in (ROOT/"experiments/data/fresh.jsonl")
             .read_text(encoding="utf8").splitlines()]
    tests = [q for q in CASES if q["split"] == "test"]
    result = dict(env=env, policies=POLICIES, context=512, workloads={})
    engines = {p: Executor(model, width=w, page=size, continuous=c)
               for p, (w, size, c) in POLICIES.items()}
    eos = engines["serial"].eos
    result["eos"] = sorted(eos)
    for name, cases, caps in [("mixed", tests, [32, 4, 8, 16]), ("uniform", fresh, [12])]:
        requests = [Request(q["id"], tuple(tok.apply_chat_template(
            messages(q), tokenize=True, add_generation_prompt=True)), caps[i % len(caps)])
            for i, q in enumerate(cases)]
        print(name, len(requests), "max input", max(len(q.ids) for q in requests), flush=True)
        if any(len(q.ids)+q.limit-1 > 512 for q in requests):
            raise ValueError("Context limit")
        oracle = {q.key: reference(model, q, eos) for q in requests}
        print("Native reference complete", flush=True)
        warm = [Request(q.key, q.ids, 3) for q in requests[:4]]
        for executor in engines.values():
            executor.run(warm)
        runs = []
        for rnd in range(3):
            for policy in rng.sample(list(POLICIES), len(POLICIES)):
                data = engines[policy].run(requests)
                runs.append(dict(round=rnd, policy=policy, **data))
                diff = [k for k in oracle if oracle[k] != data["tokens"][k]]
                print(name, rnd, policy, round(data["ms"]), "ms, differences", diff, flush=True)
        result["workloads"][name] = dict(requests=[vars(q) for q in requests],
                                         oracle=oracle, runs=runs)
    return result


if __name__ == "__main__":
    main(run)

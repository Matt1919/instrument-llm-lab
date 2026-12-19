"""Feasibility data only. Replay one real label position per request. No new kernel."""

import json
import os
import random
import statistics as st
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import xgrammar as xgr
from benchmarks.qwen35_adaptive_paired import new_matcher
from gsp.triton_runtime import (
    adaptive_grammar_logits,
    dense_masked_logits,
    full_word_fraction_cpu,
)
from transformers import AutoModelForCausalLM, AutoTokenizer


def dump(fn, x):
    Path(fn).write_text(json.dumps(x, indent=1, ensure_ascii=False), encoding="utf8")


def cases():
    cards = {
        r["id"]: r
        for r in map(
            json.loads,
            (Path(os.environ["ILAB"]) / "data/cases.jsonl")
            .read_text(encoding="utf8")
            .splitlines(),
        )
    }
    # Manually set three conditions per probe. Different paraphrases of the same cards are not independent samples.
    specs = [
        (
            "R11",
            "Auxiliary AC frequency of 8 kHz within range at current range",
            "200 mA",
            "2 A",
        ),
        (
            "R11",
            "Auxiliary AC frequency within range on 10 A, input frequency",
            "500 Hz",
            "8100 Hz",
        ),
        (
            "R11",
            "Auxiliary AC frequency within range on 20 mA, input frequency",
            "30 Hz",
            "1 Hz",
        ),
        (
            "T05",
            "Within stated full-accuracy operating interval at temperature",
            "25 C",
            "60 C",
        ),
        ("T05", "Within storage temperature limits at temperature", "65 C", "80 C"),
        (
            "T08",
            "Altitude at or below the specified maximum, site altitude",
            "1000 m",
            "3000 m",
        ),
        ("T11", "Z2001 within specified measurement interval for temperature", "30 C", "90 C"),
        (
            "R02",
            "Rate listed for fast two-wire resistance mode, recorded rate",
            "50 readings/s",
            "25 readings/s",
        ),
        (
            "R02",
            "Rate listed for fast four-wire resistance mode, recorded rate",
            "25 readings/s",
            "50 readings/s",
        ),
        ("R05", "Matches a four-wire PT100 accessory, accessory code", "HZ887", "HZ812"),
        (
            "R06",
            "Sufficient warm-up for DC accuracy reference given other conditions met, elapsed",
            "100 min",
            "30 min",
        ),
        ("R08", "Fits within internal logging capacity, requested readings", "42000", "55000"),
    ]
    out = []
    for i, (key, desc, a, b) in enumerate(specs):
        for state, expected in [(a, "allow"), (b, "reject"), ("unknown", "clarify")]:
            out.append(
                dict(
                    family=i,
                    card=key,
                    evidence=cards[key]["evidence"],
                    condition=desc,
                    value=state,
                    gold=expected,
                )
            )
    random.Random(210).shuffle(out)
    return out


@torch.inference_mode()
def main():
    torch.manual_seed(211)
    tok = AutoTokenizer.from_pretrained(os.environ["GSP_MODEL"])
    model = (
        AutoModelForCausalLM.from_pretrained(
            os.environ["GSP_MODEL"], dtype=torch.float16, low_cpu_mem_usage=True
        )
        .to("cuda")
        .eval()
    )
    W = model.lm_head.weight
    V = W.shape[0]
    schema = {
        "type": "object",
        "properties": {"decision": {"type": "string", "enum": ["allow", "reject", "clarify"]}},
        "required": ["decision"],
        "additionalProperties": False,
    }
    cc = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok, vocab_size=V))
    data = cases()
    dump("instrument-inputs.json", dict(schema=schema, cases=data))
    states = []
    pred = []
    for j, x in enumerate(data):
        content = (
            "Use only this evidence to check a record. If the value is unknown, clarify. If the condition holds, allow. If it fails, reject. Reply with only a compact JSON object with one key decision: allow, reject or clarify.\nEvidence: "
            + x["evidence"]
            + "\nCondition: "
            + x["condition"]
            + ". Value: "
            + x["value"]
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt").cuda()
        g = new_matcher(cc, schema)
        past = None
        ans = []
        eq = []
        top = []
        masks = []
        snap = None
        for step in range(22):
            if g.is_terminated():
                break
            mask = xgr.allocate_token_bitmask(1, V)
            g.fill_next_token_bitmask(mask)
            num = int(np.unpackbits(mask.numpy().view("uint8")).sum())
            out = model.model(
                input_ids=ids, use_cache=True, past_key_values=past, return_dict=True
            )
            h = out.last_hidden_state[:, -1].contiguous()
            past = out.past_key_values
            mg = mask.cuda()
            a = dense_masked_logits(h, W, mg).reshape(-1)
            b, route = adaptive_grammar_logits(
                h, W, mg, full_word_fraction=full_word_fraction_cpu(mask)
            )
            b = b.reshape(-1)
            eq.append(bool(torch.equal(torch.isfinite(a), torch.isfinite(b))))
            top.append(bool(a.argmax().item() == b.argmax().item()))
            val = int(a.argmax().item())
            token = tok.decode([val])
            masks.append([num, int((mask != 0).sum()), token])
            if (
                any(z in token for z in ("allow", "reject", "clarify", "clar", "rej", "all"))
                and snap is None
            ):
                snap = (h.clone(), mask.clone(), step)
            assert g.accept_token(val)
            ans.append(val)
            ids = torch.tensor([[val]], device="cuda")
        s = tok.decode(ans, skip_special_tokens=True)
        try:
            decision = json.loads(s)["decision"]
        except Exception:
            decision = "parse_error"
        pred.append(
            {
                **x,
                "greedy": decision,
                "text": s,
                "valid": decision in ("allow", "reject", "clarify"),
                "steps": masks,
                "equal": eq,
                "top1": top,
                "select_step": snap[2] if snap else None,
            }
        )
        if snap:
            states.append(snap)
        print(j, x["gold"], decision, len(ans), all(eq), all(top), pred[-1]["select_step"])
    dump("instrument-predictions.json", pred)
    print("pred", len(states), Counter((x["gold"], x["greedy"]) for x in pred))
    assert len(states) >= 4
    # 4 narrow captured rows, then replace 0/1/2/3/4 masks by fully permissive masks. Same hidden vectors by construction.
    rng = random.Random(222)
    reports = []
    for nfree in [0, 1, 2, 3, 4]:
        batches = []
        for j in range(0, len(states) - 3, 4):
            ss = states[j : j + 4]
            h = torch.cat([i[0] for i in ss])
            cpu = torch.cat([i[1] for i in ss])
            free = rng.sample(range(4), nfree)
            cpu[free] = -1
            perm = free + [i for i in range(4) if i not in free]
            ix = torch.tensor(perm, device="cuda")
            undo = ix.argsort()
            m = cpu.cuda()
            fr = full_word_fraction_cpu(cpu)
            batches.append((h, m, fr, ix, undo))

        def run(a, kind):
            h, m, fr, ix, undo = a
            if kind == "dense":
                return dense_masked_logits(h, W, m)
            if kind == "gsp":
                return adaptive_grammar_logits(h, W, m, full_word_fraction=fr)[0]
            if kind == "split":
                if nfree == 4:
                    return dense_masked_logits(h, W, m)
                if nfree == 0:
                    return adaptive_grammar_logits(h, W, m, full_word_fraction=fr)[0]
                hh = h.index_select(0, ix)
                mm = m.index_select(0, ix)
                p = dense_masked_logits(hh[:nfree], W, mm[:nfree]).reshape(nfree, -1)
                q = adaptive_grammar_logits(
                    hh[nfree:], W, mm[nfree:], full_word_fraction=[0.0] * (4 - nfree)
                )[0].reshape(4 - nfree, -1)
                return torch.cat([p, q]).index_select(0, undo)

        checks = []
        for a in batches:
            gold = run(a, "dense")
            for k in ("gsp", "split"):
                y = run(a, k)
                checks.append(
                    [
                        k,
                        bool(torch.equal(y.isfinite(), gold.isfinite())),
                        bool(torch.equal(y.argmax(-1), gold.argmax(-1))),
                    ]
                )
        for _ in range(8):
            for k in ("dense", "gsp", "split"):
                run(batches[0], k).argmax(-1)
        torch.cuda.synchronize()
        times = []
        for trial in range(45):
            a = batches[trial % len(batches)]
            order = rng.sample(["dense", "gsp", "split"], 3)
            row = {}
            for k in order:
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                start = time.perf_counter_ns()
                t0.record()
                for _ in range(5):
                    run(a, k).argmax(-1)
                t1.record()
                t1.synchronize()
                row[k] = [t0.elapsed_time(t1) / 5, (time.perf_counter_ns() - start) / 5e6]
            times.append(row)
        summary = {
            k: round(st.median(t[k][0] for t in times), 4) for k in ("dense", "gsp", "split")
        }
        print(nfree, summary, sum(not t[2] for t in checks))
        reports.append(dict(free=nfree, summary=summary, checks=checks, times=times))
        dump("mixed-head.json", reports)


if __name__ == "__main__":
    main()

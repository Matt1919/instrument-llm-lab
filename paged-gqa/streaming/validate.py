"""Exact greedy checks against the archived outputs and longer native decodes."""

import torch

from online.transport import Job

from .workload import run


def native(model, job, limit, stops):
    ids = torch.tensor([job["ids"]], device=model.device)
    cache = None
    result = []
    for _ in range(limit):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        result.append(ids.item())
        if result[-1] in stops:
            break
    return result


def reference(model, trace):
    examples = ["T05", "R07", "R06", "T10"]
    return {k: native(model, trace["jobs"][k], 40, trace["eos"]) for k in examples}


def first_diff(actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            return i + 1
    return None if len(actual) == len(expected) else min(len(actual), len(expected)) + 1


def check_paths(engine, first, extra):
    jobs = first["jobs"]
    keys = list(jobs)
    early = {}
    reused = engine.pool.table.reuses
    for start in range(0, len(keys), 4):
        early.update(run(engine, [jobs[k] for k in keys[start : start + 4]]))
    longer = run(engine, [dict(jobs[k], limit=40) for k in extra])
    # Cancel an active long sequence after its first decode step. Keep the
    # surviving request alive, then reclaim the freed pages in a new batch.
    cancelled = Job(**jobs["R08-manual"])
    live = Job(**jobs["R07"])
    engine.add(cancelled)
    engine.add(live)
    engine.step()
    engine.step()
    if cancelled.key not in engine.active:
        raise AssertionError("lost cancellation test case")
    cancelled.cancelled.set()
    engine.release(cancelled.key)
    engine.pool.table.check()
    survivor = [live]
    for k in ["T08", "T10", "R09-manual"]:
        survivor.append(Job(**jobs[k]))
        engine.add(survivor[-1])
    while engine.active:
        engine.step()
    engine.pool.table.check()
    if (
        len(engine.pool.table.free) != engine.pool.table.count
        or engine.pool.table.reuses <= reused
    ):
        raise AssertionError("no release and reuse observed")
    after = {j.key: j.tokens for j in survivor}
    errors = {}
    for name, actual, expected in [
        ("archive", early, first["oracle"]),
        ("long", longer, extra),
        ("survivors", after, first["oracle"]),
    ]:
        for k, tokens in actual.items():
            index = first_diff(tokens, expected[k])
            if index is not None:
                errors[f"{name}/{k}"] = index
    return dict(
        archive=early,
        long=longer,
        survivors=after,
        cancelled=len(cancelled.tokens),
        reused=engine.pool.table.reuses - reused,
        free_pages=len(engine.pool.table.free),
        errors=errors,
    )

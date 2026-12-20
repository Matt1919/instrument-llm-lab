"""Run GPU checks before recording the matched experiment."""

import argparse
from pathlib import Path
import random
import torch

from online.transport import Job, Server
from serving.pages import PageTable
from streaming.serve import probe
from streaming.validate import reference, check_paths, native
from streaming.workload import read_trace, run, load, save
from versus.runner import digest
from mixed.attention import write
from .engine import Worker, Slice
from .attention import attend
from .layout import pack, CAPS


def check(test, why):
    if not test:
        raise AssertionError(why)


def tensor_checks():
    torch.manual_seed(654)
    data = torch.empty(1, 2, 8192, 2, 128, dtype=torch.float16, device="cuda")
    state = Slice(data, 320)
    results = []
    for i, (old, pieces) in enumerate(
        [
            ([241, 18], [(33, 67), (419, 173)]),
            ([], [(895, 271)]),
            ([2047], [(1789, 259)]),
            ([], [(0, 64), (63, 1), (0, 182), (11, 61)]),
            ([5, 257, 1023], [(128, 316)]),
            ([], [(1721, 1), (1, 257)]),
            ([], [(896, 128), (704, 192)]),
        ]
    ):
        table = PageTable(512, 16)
        random.Random(413 + i).shuffle(table.free)
        data.fill_(float("nan"))
        starts = old + [s for s, _ in pieces]
        for j, n in enumerate(starts):
            if n:
                slots = table.append(j, n)
                data[:, :, slots] = torch.randn(
                    1, 2, n, 2, 128, dtype=data.dtype, device=data.device
                )
        batch = pack(
            table,
            dict.fromkeys(range(len(old)), 5),
            {len(old) + j: [7] * n for j, (_, n) in enumerate(pieces)},
            320,
        )
        state.bind(batch)
        q, k, v = [
            torch.randn(320, h, 128, dtype=data.dtype, device=data.device)
            for h in (12, 2, 2)
        ]
        for x in (q, k, v):
            x[batch.real :] = float("nan")
        expected = data.clone()
        for j, x in enumerate((k, v)):
            expected[0, j, state.slots[: batch.real].long()] = x[: batch.real]
        write(k, v, state.slots, *data[0])
        out = attend(q, k, v, *data[0], state)
        torch.testing.assert_close(data, expected, atol=0, rtol=0, equal_nan=True)
        offset = 0
        worst = 0.0
        for j, start in enumerate(starts):
            slots = table.slots(j)
            n = len(slots) - start
            kk, vv = [
                x[slots].float().transpose(0, 1).repeat_interleave(6, dim=0)
                for x in expected[0]
            ]
            scores = (
                q[offset : offset + n].float().transpose(0, 1)
                @ kk.transpose(1, 2)
                / 128**0.5
            )
            scores.masked_fill_(
                torch.ones(n, len(slots), dtype=torch.bool, device="cuda").triu(
                    start + 1
                ),
                -float("inf"),
            )
            target = (scores.softmax(-1) @ vv).transpose(0, 1)
            observed = out[offset : offset + n].float()
            torch.testing.assert_close(observed, target, atol=0.003, rtol=0.003)
            worst = max(worst, (observed - target).abs().max().item())
            offset += n
        results.append(dict(old=old, pieces=pieces, max_abs=worst))
    return results


def streaks(worker, model, f):
    # Compare all capacities against native prefill. Then visit them in a different order.
    template = f["jobs"]["R07"]["ids"]
    answers = {}
    jobs = {}
    for cap in CAPS:
        n = cap - 1
        ids = template[:3] + [220] * max(0, n - len(template)) + template[3 : 3 + n - 3]
        job = dict(key=str(cap), ids=ids, limit=2)
        jobs[cap] = job
        answers[cap] = native(model, job, 2, f["eos"])
    order = list(CAPS)
    random.Random(765).shuffle(order)
    sequence = [*CAPS, *order, *reversed(CAPS)]
    for c in sequence:
        j = jobs[c]
        got = run(worker, [j])[str(c)]
        check(got == answers[c], (c, got, answers[c]))
    return dict(order=sequence, expected=answers)


@torch.inference_mode()
def main(args):
    first, _ = read_trace()
    tests = tensor_checks()
    print("Attention reference", max(r["max_abs"] for r in tests))
    model = load(args.model, first)
    w = Worker(model)
    w.prepare(first)
    extra = reference(model, first)
    paths = check_paths(w, first, extra)
    check(not paths["errors"], paths["errors"])
    check(paths["archive"] == first["oracle"], "archived tokens")
    print("Archive, longer generation and cancellation passed")
    old = Job(**first["jobs"]["R07"])
    new = Job(**first["jobs"]["R08-manual"])
    w.add(old)
    w.step()
    w.add(new)
    w.step()
    partial = w.pool.table.length[new.key]
    check(
        not new.tokens and 0 < partial < len(new.ids) and len(old.tokens) == 2,
        "premature emission",
    )
    try:
        w.prepare(first)
    except RuntimeError as e:
        check("idle" in str(e), e)
    else:
        raise AssertionError("live recapture")
    w.release(new.key)
    retry = Job(**first["jobs"][new.key])
    w.add(retry)
    while w.active:
        w.step()
    check(
        all(j.tokens == first["oracle"][j.key] for j in (old, retry)),
        "cancel and reuse",
    )
    longs = [j for k, j in first["jobs"].items() if k.endswith("-manual")]
    for group in (longs, list(reversed(longs))):
        result = run(w, group)
        check(all(v == first["oracle"][k] for k, v in result.items()), "four manuals")
    visits = streaks(w, model, first)
    with Server(w) as server:
        health = probe(server, first)
    w.pool.table.check()
    check(not w.active and len(w.pool.table.free) == 512, "cache leak")
    save(
        args.output,
        dict(
            sources={
                x: digest(Path(__file__).with_name(x))
                for x in ("engine.py", "layout.py", "attention.py", "verify.py")
            },
            weights=first["env"]["weights"],
            kernels=tests,
            paths=paths,
            native=extra,
            cancel_after=partial,
            visits=visits,
            http=health,
            counts=w.stats,
        ),
    )
    print("Checks passed", partial, len(visits["order"]), dict(w.stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())

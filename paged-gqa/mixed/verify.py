"""Independent attention, cache and sequence checks on the local CUDA device."""

import argparse
from pathlib import Path
import random
import time

import torch
from online.transport import Job, Server
from serving.pages import PageTable
from streaming.serve import probe, boundary_probe
from streaming.validate import reference, check_paths
from streaming.workload import load, read_trace, save, run
from versus.diagnose import interfere, NEW
from versus.runner import Graphs, digest

from .layout import pack
from .engine import Worker, Inputs
from .attention import attend, write


def checked(test, why):
    if not test:
        raise RuntimeError(why)


def tensor_test():
    """Reuse a captured kernel with different logical sequences on scrambled pages."""
    torch.manual_seed(341)
    device = "cuda"
    storage = torch.full(
        (1, 2, 8192, 2, 128), float("nan"), dtype=torch.float16, device=device
    )
    pool_k, pool_v = storage[0].unbind()
    state = Inputs(storage, 288)
    q, k, v = (
        torch.empty(288, h, 128, device=device, dtype=torch.float16) for h in [12, 2, 2]
    )

    def forward():
        write(k, v, state.slots, pool_k, pool_v)
        return attend(q, k, v, pool_k, pool_v, state)

    graph = None
    cases = []
    for i, (old, news) in enumerate(
        [
            ([], [225]),
            ([16, 255, 1709], [224]),
            ([2047], [1, 17, 125]),
            ([257, 32], [66, 128]),
            ([], [1, 63, 64, 65]),
            ([1], [287]),
            ([38, 49, 91], [1]),
        ]
    ):
        table = PageTable(512, 16)
        random.Random(400 + i).shuffle(table.free)
        storage.fill_(float("nan"))
        for j, n in enumerate(old):
            ids = table.append(j, n)
            storage[:, :, ids] = torch.randn(
                1, 2, n, 2, 128, dtype=q.dtype, device=device
            )
        batch = pack(
            table,
            dict.fromkeys(range(len(old)), 42),
            {str(j): [7] * n for j, n in enumerate(news)},
            cap=288,
        )
        state.bind(batch)
        for x in (q, k, v):
            x.normal_()
            x[batch.real :] = float("nan")
        expected = storage.clone()
        expected[0, 0, state.slots[: batch.real].long()] = k[: batch.real]
        expected[0, 1, state.slots[: batch.real].long()] = v[: batch.real]
        if graph is None:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                forward()
                forward()
            side.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                out = forward()
        graph.replay()
        torch.testing.assert_close(storage, expected, atol=0, rtol=0, equal_nan=True)
        offset = 0
        err = 0.0
        for j, key in enumerate(batch.keys):
            slots = table.slots(key)
            width = 1 if j < len(old) else len(slots)
            qq = q[offset : offset + width].float().transpose(0, 1)
            kk, vv = (
                x[slots].float().transpose(0, 1).repeat_interleave(6, dim=0)
                for x in expected[0]
            )
            scores = qq @ kk.transpose(1, 2) / (128**0.5)
            if width > 1:
                scores.masked_fill_(
                    torch.ones(width, width, dtype=torch.bool, device=device).triu(1),
                    float("-inf"),
                )
            oracle = (scores.softmax(-1) @ vv).transpose(0, 1)
            actual = out[offset : offset + width].float()
            torch.testing.assert_close(actual, oracle, atol=0.003, rtol=0.003)
            err = max(err, (actual - oracle).abs().max().item())
            offset += width
        cases.append(dict(old=old, new=news, max_abs=err))
    return cases


def modes(w, f):
    """Use the same weights, allocator, kernels and buckets in each arm."""
    result = []
    rng = random.Random(4432)
    with Graphs() as graphs:
        for rep in range(-1, 12):
            for mix, enabled in rng.sample(
                [(False, False), (True, False), (False, True), (True, True)], 4
            ):
                w.mix, w.graphs = mix, enabled
                for name in rng.sample(list(NEW), 3):
                    row = interfere(w, f, name, rep, graphs)
                    checked(row["correct"], row)
                    if rep >= 0:
                        result.append(dict(mixed=mix, graphs=enabled, **row))
    w.mix, w.graphs = True, True
    return result


@torch.inference_mode()
def main(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    sources = {
        name: digest(Path(__file__).with_name(name))
        for name in ("attention.py", "layout.py", "engine.py", "verify.py")
    }
    data = dict(sources=sources, kernels=tensor_test())
    save(folder / "checks.json", data)
    print("Kernel and write checks", max(r["max_abs"] for r in data["kernels"]))
    f, _ = read_trace()
    data["weights"] = f["env"]["weights"]
    model = load(args.model, f)
    extra = reference(model, f)
    w = Worker(model)
    start = time.perf_counter()
    w.prepare(f)
    print(
        "Prepared",
        len(w.buckets),
        round(time.perf_counter() - start, 2),
        round(torch.cuda.memory_allocated() / 2**20, 1),
        "MiB",
    )
    paths = check_paths(w, f, extra)
    data.update(paths=paths, native=extra)
    save(folder / "checks.json", data)
    print("Trajectories", paths["errors"], "reuses", paths["reused"])
    checked(not paths["errors"], "trajectory difference")
    data["boundary"] = boundary_probe(w, model, f)
    runs = []
    for keys in (["T05"], ["R07"], ["R06"], ["R06", "R07"], ["R07", "R06"], ["T05"]):
        tokens = run(w, [f["jobs"][k] for k in keys])
        checked(all(tokens[k] == f["oracle"][k] for k in keys), keys)
        runs.append(keys)
    data["reorders"] = runs
    first = Job(**f["jobs"]["R07"])
    w.add(first)
    w.step()
    try:
        w.prepare(f)
    except RuntimeError as ex:
        checked("idle" in str(ex), str(ex))
    else:
        raise AssertionError("live recapture")
    w.release(first.key)
    with Server(w) as srv:
        data["http"] = probe(srv, f)
    data["counts"] = dict(w.stats)
    save(folder / "checks.json", data)
    print("Lengths, order, recapture and loopback passed", data["counts"])
    results = modes(w, f)
    save(folder / "modes.json", results)
    checked(not w.active and len(w.pool.table.free) == 512, "page leak")
    print("Factorial arrival study", len(results), "all correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

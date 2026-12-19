"""Single-layer operator benchmark. GPU model/architecture in results/bench.json."""

import argparse
import collections
import statistics as st
import time

import torch
from cases import shapes
from paged_gqa import DecodePlan
from reference import SDPA, assert_valid, fp32_oracle, sample
from timing import env, measure, medians, worker, write


def setup_us(make):
    # Diagnostic only. Production schedulers should supply prevalidated metadata.
    times = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        obj = make()
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1000)
        del obj
    return round(st.median(times[2:]), 2)


def prepare(lens, seed):
    q, k, v, table, lengths = sample(lens, seed)

    def make():
        return DecodePlan(table, lengths, k.size(0))

    plan = make()
    unsplit = DecodePlan(table, lengths, k.size(0), splits=1, tile=64)
    single = DecodePlan(table, lengths, k.size(0), splits=1, tile=32)
    base = SDPA(table, lengths)
    packed = tuple(t.contiguous() for t in base.gather(k, v))
    funcs = {
        "paged": lambda: plan.run(q, k, v),
        "unsplit64": lambda: unsplit.run(q, k, v),
        "unsplit32": lambda: single.run(q, k, v),
        "repeat": lambda: base.expanded(q, k, v),
        "native": lambda: base.native(q, k, v),
        "folded": lambda: base.paged_folded(q, k, v),
        "resident": lambda: base.resident(q, *packed),
        "resident_folded": lambda: base.folded(q, *packed),
    }
    ref = fp32_oracle(q, k, v, table, lengths)
    errors = {name: assert_valid(fn(), ref) for name, fn in funcs.items()}
    info = dict(
        lengths=lens,
        seed=seed,
        splits=plan.splits,
        tile=plan.tile,
        max_abs=errors,
        scratch_bytes=4 * (plan.log_mass.numel() + plan.partial.numel()),
        plan_setup_us=setup_us(make),
        sdpa_setup_us=setup_us(lambda: SDPA(table, lengths)),
    )
    return funcs, info


def trace(funcs):
    """Separate eager trace. Count device activities, never nested CPU spans."""
    from torch.profiler import ProfilerActivity, profile

    result = {}
    for name, fn in funcs.items():
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result_tensor = fn()
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - before
        del result_tensor
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pf:
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
        ops, kernels = collections.Counter(), collections.Counter()
        for evt in pf.events():
            # Triton launches have no parent aten op. Count device records directly.
            if evt.device_type == torch.autograd.DeviceType.CUDA:
                kernels[evt.name] += 1
            if evt.device_type == torch.autograd.DeviceType.CPU:
                for ker in evt.kernels:
                    ops[evt.name] += 1
        result[name] = dict(ops=ops, kernel_counts=kernels, peak_increment_bytes=extra)
    return result


def main(args):
    results = dict(environment=env(), rounds=args.rounds, inner=args.inner, cases=[])
    for index, (tag, lens) in enumerate(shapes()):
        funcs, row = prepare(lens, 9500 + index)
        row["case"] = tag
        for mode in ("graph", "eager"):
            rows = measure(funcs, mode, args.rounds, args.inner, 800 + index)
            row[mode] = dict(us=medians(rows), samples=rows)
            print(tag, mode, row[mode]["us"], "max_abs", row["max_abs"]["paged"])
        results["cases"].append(row)
        write("bench.json", results)
    print("Done:", len(results["cases"]), "shapes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--rounds", type=int, default=35)
    cli.add_argument("--inner", type=int, default=8)
    opts = cli.parse_args()
    with worker():
        if opts.profile:
            meth, meta = prepare(dict(shapes())["lab-mix"], 9512)
            observed = trace(meth)
            write("profile.json", dict(environment=env(), shape=meta, calls=10, paths=observed))
            for key, entry in observed.items():
                print(key, entry["ops"], entry["peak_increment_bytes"])
        else:
            main(opts)

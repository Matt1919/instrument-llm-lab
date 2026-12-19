"""Limited development sweep. Do not use these runs as evaluation results."""

from paged_gqa import DecodePlan
from reference import SDPA, assert_valid, fp32_oracle, sample
from timing import env, measure, medians, worker, write


def main():
    data = []
    for lens in ([256], [1024] * 4, [1712, 226, 225, 257]):
        q, k, v, table, lengths = sample(lens, seed=776)
        ref = fp32_oracle(q, k, v, table, lengths)
        base = SDPA(table, lengths)
        meth = {"sdpa": lambda: base.native(q, k, v)}
        for tile in (64, 32):
            for splits in (1, 2, 4, 8, 16, 32):
                if splits > max(lens) / tile + 1:
                    continue
                plan = DecodePlan(table, lengths, k.shape[0], splits=splits, tile=tile)
                assert_valid(plan.run(q, k, v), ref)
                meth[f"n{tile}-s{splits}"] = lambda p=plan: p.run(q, k, v)
        rows = measure(meth, "graph", 12, 12, 24)
        print(lens, sorted(medians(rows).items(), key=lambda x: x[1]))
        data.append(dict(lengths=lens, graph_us=medians(rows), trials=rows))
        write("calibration.json", dict(environment=env(), cases=data))


if __name__ == "__main__":
    with worker():
        main()

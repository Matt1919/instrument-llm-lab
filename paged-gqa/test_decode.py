"""No pytest dependency. Run python -m unittest -v test_decode."""

import unittest

import torch
from paged_gqa import DecodePlan
from reference import SDPA, assert_valid, fp32_oracle, sample


class TestDecode(unittest.TestCase):
    def setUp(self):
        torch.backends.cuda.matmul.allow_tf32 = False

    def test_edges(self):
        worst = 0.0
        cases = [
            [1],
            [15, 16, 17],
            [31, 32, 33, 64],
            [63, 65, 127, 128, 129],
            [1712, 226, 225, 257],
            [2048],
            [17, 9, 144, 352, 987, 65, 899, 2047],
        ]
        for i, seq in enumerate(cases):
            q, k, v, table, lens = sample(seq, 370 + i, poison=True)
            ref = fp32_oracle(q, k, v, table, lens)
            for splits in (1, 4, None):
                with self.subTest(lengths=seq, splits=splits):
                    plan = DecodePlan(table, lens, k.size(0), splits=splits)
                    plan.partial.fill_(float("nan"))
                    plan.log_mass.fill_(float("nan"))
                    worst = max(worst, assert_valid(plan.run(q, k, v), ref))
            base = SDPA(table, lens)
            for fn in (base.native, base.expanded):
                assert_valid(fn(q, k, v), ref)
        print("edge cases, 21 Triton comparisons. Worst abs:", worst)

    def test_shared_prefix_and_private_tail(self):
        q, k, v, table, lens = sample([33, 33], 98)
        table[1, :2] = table[0, :2]
        plan = DecodePlan(table, lens, len(k), splits=4)
        before = plan.run(q, k, v)
        assert_valid(before, fp32_oracle(q, k, v, table, lens))
        v[table[1, 2].item(), 0] += 300
        after = plan.run(q, k, v)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertFalse(torch.equal(before[1], after[1]))
        assert_valid(after, fp32_oracle(q, k, v, table, lens))

    def test_reused_scratch_and_extreme_logits(self):
        q, k, v, table, lens = sample([33, 517], 51, poison=True)
        plan = DecodePlan(table, lens, len(k), splits=16)
        for query in (q, -q, q * 5, torch.zeros_like(q)):
            assert_valid(plan.run(query, k, v), fp32_oracle(query, k, v, table, lens))

    def test_invalid_metadata_and_inputs(self):
        q, k, v, table, lens = sample([17], 55)
        for bad in (0, 33, -1):
            with self.assertRaises(ValueError):
                DecodePlan(table, lens.new_tensor([bad]), len(k))
        with self.assertRaises(ValueError):
            DecodePlan(table, lens, len(k), splits=3)
        with self.assertRaises(ValueError):
            DecodePlan(table.long(), lens, len(k))
        plan = DecodePlan(table, lens, len(k))
        for invalid in (-1, len(k)):
            table[0, 1] = invalid
            with self.assertRaises(ValueError):
                DecodePlan(table, lens, len(k))
        for query in (q.float(), q[:, :6], q.expand(2, -1, -1)):
            with self.assertRaises(ValueError):
                plan.run(query, k, v)


if __name__ == "__main__":
    unittest.main(verbosity=2)

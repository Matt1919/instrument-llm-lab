"""CPU-only input and capacity checks."""

import unittest
from serving.pages import PageTable
from .layout import WIDTH, COLS, capacity, pack, tiles


class LayoutTests(unittest.TestCase):
    def test_boundary(self):
        for n in range(1, 8193):
            self.assertGreaterEqual(capacity(n), n)
        for n in [0, -1, 8193]:
            with self.assertRaises(ValueError):
                capacity(n)

    def test_reordered_noncontiguous_history(self):
        t = PageTable(512, 16)
        t.append("a", 16)
        t.append("b", 18)
        plan = pack(t, {"b": 7, "a": 42}, {"c": [8, 9], "d": [6]})
        self.assertEqual(plan.keys, ["b", "a", "c", "d"])
        cap = plan.cap
        self.assertEqual(plan.values[:5], [7, 42, 8, 9, 6])
        self.assertEqual(plan.values[cap : cap + 5], [18, 16, 0, 1, 0])
        self.assertEqual(plan.values[2 * cap : 2 * cap + 5], [34, 48, 64, 65, 80])
        self.assertEqual(set(plan.values[2 * cap + 5 : 3 * cap]), {-1})
        self.assertEqual(plan.values[3 * cap : 3 * cap + 8], [0, 1, 3, 4, 19, 17, 0, 0])
        self.assertEqual(plan.values[-3 * tiles(cap) :][:6], [2, 2, 0, 4, 1, 0])
        self.assertEqual(
            len(plan.values), 3 * cap + 2 * WIDTH + WIDTH * COLS + 3 * tiles(cap)
        )
        t.check()

    def test_full(self):
        t = PageTable(512, 16)
        result = pack(t, {}, {i: [1] * 2048 for i in range(4)})
        self.assertEqual((result.real, len(t.free)), (8192, 0))
        self.assertEqual(len(set(result.values[16384:24576])), 8192)
        t.check()

    def test_invalid_batch_leaves_table_untouched(self):
        table = PageTable(2, 16)
        table.append("a", 16)
        for args in [
            ({"a": 1}, {"b": [4]}),
            ({"b": 1}, {"x": [5]}),
            ({}, {"a": [1]}),
            ({}, {"x": []}),
        ]:
            with self.assertRaises((ValueError, MemoryError)):
                pack(table, *args)
            self.assertEqual(table.length, {"a": 16})
            table.check()


if __name__ == "__main__":
    unittest.main()

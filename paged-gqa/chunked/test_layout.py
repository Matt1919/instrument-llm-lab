import unittest

from serving.pages import PageTable
from .layout import BUDGET, CAPS, CONTEXT, pack, select


class TestPlan(unittest.TestCase):
    def test_uncontended(self):
        for n in range(1, CONTEXT + 1):
            table = PageTable(512, 16)
            ids = {"one": [7] * n}
            self.assertEqual(select(table, ids, 0), ids)
            b = pack(table, {}, ids)
            self.assertIn(b.cap, CAPS)
            self.assertGreaterEqual(b.cap, n)

    def test_progress_and_cancellation(self):
        t = PageTable(512, 16)
        ids = {"a": list(range(2047)), "b": [1] * 249, "c": [2] * 226}
        t.append("d", 17)
        one = select(t, ids, 1)
        self.assertEqual(len(one["a"]), BUDGET - 1 - 249 - 226)
        b = pack(t, {"d": 1}, one)
        self.assertEqual(b.real, BUDGET)
        for k in ("b", "c"):
            t.release(k)
        two = select(t, {"a": ids["a"]}, 1)
        c = pack(t, {"d": 1}, two)
        self.assertEqual(c.values[c.cap + 1], len(one["a"]))
        self.assertEqual(two["a"][0], len(one["a"]))
        self.assertEqual(
            c.values[2 * c.cap + 1 : 2 * c.cap + c.real], t.slots("a")[len(one["a"]) :]
        )
        for k in ("a", "d"):
            t.release(k)
        t.check()
        self.assertEqual(len(t.free), 512)

    def test_four_long(self):
        t = PageTable(512, 16)
        pending = {k: [k] * 2048 for k in range(4)}
        count = 0
        while pending:
            batch = select(t, pending, 0)
            pack(t, {}, batch)
            for k in batch:
                if t.length[k] == CONTEXT:
                    pending.pop(k)
            count += 1
            self.assertLess(count, 12)
        t.check()
        self.assertEqual(len(t.free), 0)

    def test_invalid_is_atomic(self):
        t = PageTable(2, 16)
        t.append("x", 15)
        for old, pieces in [
            ({"x": 1}, {"x": [2]}),
            ({"bad": 0}, {"b": [1]}),
            ({}, {"b": [1] * 17}),
            ({}, {"x": []}),
        ]:
            with self.assertRaises((MemoryError, ValueError)):
                pack(t, old, pieces)
            self.assertEqual(t.length, {"x": 15})
            t.check()

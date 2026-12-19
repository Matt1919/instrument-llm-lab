"""Quick deterministic unit tests. No GPU, model snapshot or HTTP service required."""

import unittest
from types import SimpleNamespace

import torch

from serving.pages import PageTable

from .backend import DecodeState, HostBatch, snapshot
from .packed import Prompt, attend
from .results import paired
from .validate import first_diff


class MetadataTest(unittest.TestCase):
    def test_page_boundary_and_reorder(self):
        table = PageTable(32, 16)
        table.append("a", 256)
        table.append("b", 15)
        state = snapshot({"b": [9], "a": [3]}, table, 512)
        self.assertEqual(state.tokens, [9, 3])
        self.assertEqual(state.positions, [15, 256])
        self.assertEqual(state.writes, [271, 272])
        self.assertEqual(state.capacity, 512)
        table.check()

    def test_no_partial_append_on_invalid_input(self):
        table = PageTable(32, 16)
        table.append("a", 16)
        table.append("b", 256)
        for bad in ({"a": [1], "b": [1]}, {"a": [1], "c": [1]}, {"a": [1, 2]}):
            with self.assertRaises(ValueError):
                snapshot(bad, table, 256)
            self.assertEqual(table.length, {"a": 16, "b": 256})

    def test_bad_write_map(self):
        state = DecodeState(torch.zeros(1, 2, 256, 2, 128), 2, 256, "folded")
        for ids, writes in (
            ([[0], [0]], [4, 4]),
            ([[0], [1]], [4, 21]),
            ([[0], [16]], [4, 260]),
        ):
            with self.assertRaises(ValueError):
                state.bind(HostBatch([1, 2], [4, 4], ids, writes, 256))


class PromptTest(unittest.TestCase):
    def test_position_reset_and_page_write(self):
        pool = SimpleNamespace(
            table=PageTable(4, 16),
            tensor=torch.tensor,
            context=32,
            storage=torch.zeros(1, 2, 64, 2, 128),
        )
        prompt = Prompt(pool, {"a": [2, 3], "b": [6, 7, 8]})
        self.assertEqual(prompt.positions.tolist(), [[0, 1, 0, 1, 2]])
        self.assertEqual(prompt.last.tolist(), [1, 4])
        self.assertEqual(prompt.slots.tolist(), [0, 1, 16, 17, 18])
        src = torch.arange(5.0).view(1, 1, 5, 1).expand(1, 2, 5, 128)
        prompt.update(src, -src, 0)
        self.assertEqual(pool.storage[0, 1, 17, 0, 1].item(), -3.0)
        self.assertEqual(pool.storage[0, 0, 2, 0, 0].item(), 0.0)

    def test_no_cross_prompt_or_future_leakage(self):
        q = torch.zeros(1, 12, 5, 8)
        k = torch.zeros(1, 2, 5, 8)
        v = torch.tensor([2.0, 6.0, 1.0, 3.0, 8.0]).view(1, 1, 5, 1).expand_as(k)
        out, _ = attend(None, q, k, v, None, sizes=(2, 3), scaling=1.0)
        expected = (
            torch.tensor([2.0, 4.0, 1.0, 2.0, 4.0]).view(1, 5, 1, 1).expand_as(out)
        )
        torch.testing.assert_close(out, expected)

    def test_output_and_pairing(self):
        self.assertEqual(first_diff([1, 2], [1]), 2)
        self.assertEqual(first_diff([8, 4], [8, 7]), 2)
        self.assertIsNone(first_diff([1], [1]))
        example = dict(requests=12, seeds=[dict(seed=1, tps=10), dict(seed=2, tps=11)])
        missing = dict(requests=12, seeds=example["seeds"][:1])
        self.assertIsNone(paired(example, missing))
        self.assertIsNone(paired(missing, missing))


if __name__ == "__main__":
    unittest.main()

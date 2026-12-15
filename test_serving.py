"""CPU tests. Tiny random Qwen2 checks the exact KV read/write path without downloads."""
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from serving import check
from serving.benchmark import reference
from serving.capacity import Offline, budget
from serving.pages import PageTable
from serving.runtime import Executor, Request


class Pages(unittest.TestCase):
    def test_noncontiguous_growth_and_reuse(self):
        p = PageTable(3, 2)
        self.assertEqual(p.append("a", 2), [0, 1])
        p.append("b", 2)
        p.append("a", 1)
        self.assertEqual(p.slots("a"), [0, 1, 4])
        with self.assertRaises(MemoryError):
            p.append("a", 3)
        self.assertEqual(p.slots("a"), [0, 1, 4])
        p.release("b")
        self.assertEqual(p.append("c", 1), [2])
        self.assertEqual(p.reuses, 1)
        with self.assertRaises(KeyError):
            p.release("b")
        p.check()

    def test_budget(self):
        jobs = [Request(str(i), (1,)*n, 2) for i, n in enumerate([2, 15, 16, 30, 64])]
        self.assertEqual(budget(jobs, "pages"), (160, 16))
        self.assertEqual(budget(jobs, "tight"), (260, 65))
        with self.assertRaises(ValueError):
            budget([Request("bad", (1,)*512, 2)], "full")

    def test_reject_corrupted_trace(self):
        data = check.read(check.ROOT/"serving/burst.json")
        data["workloads"]["mixed"]["runs"][0]["steps"][0][1].reverse()
        with self.assertRaisesRegex(ValueError, "Illegal admission"):
            check.burst(data)

    def test_reject_invalid_profile(self):
        d = check.read(check.ROOT/"serving/dispatch.json")
        d["traces"][0]["sdpa_args"][1] = 9
        with self.assertRaisesRegex(ValueError, "Attention call"):
            check.dispatch(d)


class Serving(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(5)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, eos_token_id=99,
                          max_position_embeddings=512, use_sliding_window=False)
        cfg._attn_implementation = "sdpa"
        cls.model = Qwen2ForCausalLM(cfg).eval()
        cls.jobs = [Request(str(i), tuple(range(1, n+1)), limit)
                    for i, (n, limit) in enumerate([(4, 9), (2, 2), (5, 3), (6, 1), (7, 5)])]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    @torch.inference_mode()
    def test_refill_and_native_parity(self):
        expected = {q.key: reference(self.model, q, {99}) for q in self.jobs}
        for continuous in [True, False]:
            engine = Executor(self.model, 2, 16, 2, continuous)
            trace = engine.run(self.jobs)
            self.assertEqual(trace["tokens"], expected)
            self.assertEqual(trace["first"]["2"] < trace["end"]["0"], continuous)
            self.assertEqual(len(engine.pool.table.free), engine.pool.table.count)
            reverse = engine.run(self.jobs[::-1])
            self.assertEqual(reverse["tokens"], expected)

    def test_small_pool(self):
        engine = Offline(self.model, self.jobs, "pages")
        self.assertEqual(engine.run(self.jobs)["tokens"], Executor(self.model).run(self.jobs)["tokens"])
        with self.assertRaises(ValueError):
            engine.run(self.jobs[:-1])

    def test_finish_and_reject(self):
        engine = Executor(self.model, width=2, context=16, page=4)
        engine.eos = set(range(64))
        self.assertTrue(all(len(s) == 1 for s in engine.run(self.jobs)["tokens"].values()))
        for jobs in [[], [self.jobs[0]]*2, [Request("x", (), 1)], [Request("x", (1,), 17)]]:
            with self.assertRaises(ValueError):
                engine.run(jobs)

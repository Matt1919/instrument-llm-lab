"""Run offline with the pinned Transformers stack. No checkpoint download."""
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from online.check import HERE, check, lines, ranks, verify
from online.engine import Scheduler
from online.transport import Job
from serving.benchmark import reference
from serving.runtime import Request


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(211)
        cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, eos_token_id=99,
                          max_position_embeddings=512, use_sliding_window=False)
        cfg._attn_implementation = "sdpa"
        cls.model = Qwen2ForCausalLM(cfg).eval()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    @torch.inference_mode()
    def test_chunk_boundary_positions_and_interleaving(self):
        for policy in ("c64", "c128"):
            engine = Scheduler(self.model, policy, context=256)
            jobs = [Job(str(n), [(i+1) % 63 for i in range(n)], 6) for n in (9, 129, 128, 65)]
            engine.add(jobs[0])
            engine.step()
            self.assertEqual(len(jobs[0].tokens), 1)
            for job in jobs[1:]:
                engine.add(job)
            # The last step was prefill, so the existing stream decodes first.
            engine.step()
            self.assertEqual(len(jobs[0].tokens), 2)
            engine.step()
            self.assertFalse(jobs[1].tokens)
            self.assertEqual(engine.pool.table.length["129"], engine.chunk)
            engine.step()
            self.assertEqual(len(jobs[0].tokens), 3)
            for _ in range(24):
                if not engine.active:
                    break
                engine.step()
            for job in jobs:
                req = Request(job.key, job.ids, job.limit)
                self.assertEqual(job.tokens, reference(self.model, req, {99}))
            self.assertFalse(engine.active)
            self.assertEqual(len(engine.pool.table.free), engine.pool.table.count)

    def test_cancel_and_reuse(self):
        e = Scheduler(self.model, "c64", width=1, context=160)
        e.add(Job("cancel", [12]*130, 2))
        e.step()
        e.release("cancel")
        self.assertEqual(len(e.pool.table.free), 10)
        e.add(Job("new", [14]*130, 2))
        for _ in range(4):
            e.step()
        self.assertFalse(e.active)

    def test_wave_gate(self):
        e = Scheduler(self.model, "waves", context=32)
        e.add(Job("x", [1, 2, 3], 1))
        self.assertEqual(e.free(), 0)
        e.step()
        self.assertEqual(e.free(), 4)

    def test_percentile_and_trace_validation(self):
        self.assertEqual(ranks([1, 3, 2, 5])["p95"], 5)
        h, *traces = lines(HERE/"http.jsonl")
        traces[0]["rows"][0]["offset"] += 1
        with self.assertRaisesRegex(ValueError, "deadline"):
            verify(h, traces)

    def test_failures_and_divergence_are_visible(self):
        h, *traces = lines(HERE/"http.jsonl")
        r = traces[0]
        r["rows"][0]["error"] = "injected disconnect"
        r["rows"][1]["tokens"][0] ^= 1
        s = verify(h, traces)[r["load"]][r["policy"]]
        self.assertEqual(s["completed"], 29)
        self.assertEqual(len(s["mismatch"]), 1)
        self.assertEqual(len(s["seeds"]), 4)

    def test_vllm_coverage(self):
        data = check(HERE)
        self.assertEqual(sum(s["completed"] for w in data.values() for s in w.values()), 600)
        for workload in data.values():
            self.assertEqual(workload["whole"]["gap_count"], workload["vllm"]["gap_count"])
            self.assertTrue(all(not row["mismatch"] for row in workload.values()))
        h = lines(HERE/"http.jsonl")[0]
        _, *traces = lines(HERE/"vllm.jsonl")
        with self.assertRaisesRegex(ValueError, "Incomplete grid"):
            verify(h, traces[:-1], other=True)

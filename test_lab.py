"""Run with python -m unittest -v. Decoder tests use deterministic CPU models."""
import random
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from engine import Engine
from tasks import CASES, evaluate


class Cache:
    def __init__(self):
        self.ids=[]
    def crop(self,n):
        self.ids=self.ids[:n]


class Tiny:
    def __init__(self, seed, disagreement):
        self.seed=seed
        self.disagreement=disagreement
    def __call__(self, tokens, past_key_values, logits_to_keep=0):
        out=[]
        for t in tokens[0].tolist():
            past_key_values.ids.append(t)
            prefix=past_key_values.ids
            key=sum(i*x for i,x in enumerate(prefix,1))+self.seed
            pred=random.Random(key).randrange(12)
            if self.disagreement and key % self.disagreement==0:
                pred=(pred+1)%12
            row=torch.zeros(12)
            row[pred]=1
            out.append(row)
        return SimpleNamespace(logits=torch.stack(out[-logits_to_keep:])[None])


class LabTests(unittest.TestCase):
    def test_decode_prefix_rollback_eos_and_length(self):
        traces=[]
        with ExitStack() as s:
            s.enter_context(patch("engine.DynamicCache",Cache))
            for name in ("synchronize","reset_peak_memory_stats","max_memory_allocated"):
                s.enter_context(patch("torch.cuda."+name,return_value=0))
            for seed in range(22):
                engine=Engine.__new__(Engine)
                engine.encode=lambda _:torch.tensor([[1,2]])
                engine.eos={11}
                engine.target=Tiny(seed,0)
                for limit in (1,4,17):
                    engine.draft=None
                    expected=engine.generate([],limit,4)
                    for disagreement in (0,1,2,5):
                        engine.draft=Tiny(seed,disagreement)
                        actual=engine.generate([],limit,4)
                        self.assertEqual((expected.ids,expected.ended),(actual.ids,actual.ended))
                        traces.extend(actual.blocks)
        self.assertTrue(any(a==k and k==4 for k,a in traces))
        self.assertTrue(any(a==0 for k,a in traces))
        self.assertTrue(any(0<a<k for k,a in traces))

    def test_scores_and_frozen_split(self):
        from collections import Counter
        import json
        self.assertEqual(Counter(c["split"] for c in CASES),{"dev":12,"test":24})
        self.assertEqual(len({c["id"] for c in CASES}),36)
        for c in CASES:
            if c["vendor"]=="R&S":
                self.assertEqual(c["split"],"test")
            obj=c["gold"].copy()
            if c["kind"]=="record":
                obj["note_zh"]="已更新记录。"
            self.assertTrue(evaluate(c,json.dumps(obj))["exact"])
        c=CASES[0]
        self.assertFalse(evaluate(c,'{"max_readings_per_s":"1000","memory_readings":10000}')["exact"])
        self.assertFalse(evaluate(c,'{"max_readings_per_s":7,"max_readings_per_s":1000,"memory_readings":10000}')["exact"])
        missing=next(c for c in CASES if c["kind"]=="missing")
        self.assertFalse(evaluate(missing,"{}")["exact"])


if __name__=="__main__":
    unittest.main()

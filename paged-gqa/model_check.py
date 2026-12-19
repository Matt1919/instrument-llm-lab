"""Optional model check. Repack existing KV for verification only, never for timing."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import transformers
from paged_gqa import DecodePlan
from reference import fp32_oracle, metadata
from timing import env, worker, write
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import AttentionInterface


class CheckStep:
    """Single-token, left-padded, full causal Qwen2 step. No general masks."""

    def __init__(self, sizes, seed):
        table, lens, count = metadata(sizes, seed, spare=2)
        self.plan = DecodePlan(table, lens, count)
        pos = torch.arange(max(sizes), device="cuda")[None, :]
        batch, offset = torch.where(pos < lens[:, None])
        self.src = (batch, offset + max(sizes) - lens[batch])
        self.dest = (table[batch, offset // 16].long(), offset % 16)
        self.buf = torch.full(
            (2, count, 16, 2, 128), float("nan"), dtype=torch.float16, device="cuda"
        )
        self.rows = []

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        assert query.size(2) == 1 and kwargs.get("sliding_window") is None
        q = query.squeeze(2).contiguous()
        k, v = self.buf.unbind()
        for dest, src in ((k, key), (v, value)):
            dest[self.dest] = src.transpose(1, 2)[self.src]
        out = self.plan.run(q, k, v)
        ref = fp32_oracle(q, k, v, self.plan.table, self.plan.lengths)
        # Also compare independently against the unpaged source, to catch repack bugs.
        errors = []
        for i, n in enumerate(self.plan.lengths.tolist()):
            qi = q[i].float().reshape(2, 6, 128)
            scores = qi @ key[i, :, -n:].float().transpose(-1, -2) * module.scaling
            expected = scores.softmax(-1) @ value[i, :, -n:].float()
            errors.append(expected.reshape(12, 128))
        dense = torch.stack(errors)
        torch.testing.assert_close(ref, dense, atol=1e-4, rtol=1e-4)
        err = (out.float() - dense).abs()
        self.rows.append(
            dict(
                layer=module.layer_idx,
                max_abs=err.max().item(),
                rms=err.square().mean().sqrt().item(),
                close=torch.allclose(out.float(), dense, atol=0.01, rtol=0.005),
            )
        )
        return out.unsqueeze(1), None


def run(args):
    with args.trace.open(encoding="utf8") as f:
        first = next(f)
    data = json.loads(first)
    jobs = data["jobs"]
    groups = [
        ["T12-manual", "R07", "T08", "T01"],
        ["R08-manual", "T02", "R10", "T10"],
        ["R02-manual", "T05", "T07", "R05"],
        ["R09-manual", "R02", "R03", "T04"],
        ["T11", "R06", "R01"],
    ]
    assert sorted(sum(groups, [])) == sorted(jobs)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )
    cfg = model.config
    assert (
        cfg.model_type,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.hidden_size,
    ) == ("qwen2", 28, 12, 2, 1536)
    result = dict(
        env=env(),
        transformers=transformers.__version__,
        source_line_sha256=hashlib.sha256(first.strip().encode()).hexdigest(),
        checkpoint=data["env"]["model"],
        groups=[],
    )
    with (args.model / "model.safetensors").open("rb") as f:
        result["weights"] = hashlib.file_digest(f, "sha256").hexdigest()
    assert result["weights"] == data["env"]["weights"]
    for i, group in enumerate(groups):
        lengths = [len(jobs[k]["ids"]) for k in group]
        width = max(lengths)
        ids = torch.tensor(
            [[0] * (width - n) + jobs[k]["ids"] for k, n in zip(group, lengths)],
            device="cuda",
            dtype=torch.long,
        )
        n = torch.tensor(lengths, device="cuda")
        mask = torch.arange(width, device="cuda")[None, :] >= width - n[:, None]
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        pre = model(
            input_ids=ids,
            attention_mask=mask.long(),
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
        token = pre.logits[:, -1].argmax(-1, keepdim=True)
        inputs = dict(
            input_ids=token,
            position_ids=n[:, None],
            attention_mask=torch.nn.functional.pad(mask.long(), (0, 1), value=1),
            use_cache=True,
            logits_to_keep=1,
        )
        ctrl = model(**inputs, past_key_values=copy.deepcopy(pre.past_key_values))
        check = CheckStep([x + 1 for x in lengths], 430 + i)
        alias = f"paged_test_{i}"
        AttentionInterface.register(alias, check)
        original = cfg._attn_implementation
        try:
            cfg._attn_implementation = alias
            candidate = model(**inputs, past_key_values=pre.past_key_values)
        finally:
            cfg._attn_implementation = original
        assert [r["layer"] for r in check.rows] == list(range(28))
        a, b = ctrl.logits[:, -1].float(), candidate.logits[:, -1].float()
        top_a, top_b = a.argmax(-1).tolist(), b.argmax(-1).tolist()
        oracle = [data["oracle"][k][:2] for k in group]
        row = dict(
            keys=group,
            lengths=lengths,
            first=token.flatten().tolist(),
            second_sdpa=top_a,
            second_triton=top_b,
            original=oracle,
            max_logit_diff=(a - b).abs().max().item(),
            layers=check.rows,
        )
        result["groups"].append(row)
        write("model.json", result)
        print(
            group,
            top_a,
            top_b,
            "max abs",
            max(r["max_abs"] for r in check.rows),
            "failed layers",
            [r["layer"] for r in check.rows if not r["close"]],
        )
        del pre, candidate, ctrl
    if not all(
        g["second_sdpa"] == g["second_triton"] and all(z["close"] for z in g["layers"])
        for g in result["groups"]
    ):
        raise AssertionError("inspect model.json for activation/token differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    with worker():
        run(parser.parse_args())

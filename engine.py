"""Batch-one, greedy Qwen inference with a prefix-verified draft and rewindable KV caches."""
from dataclasses import dataclass, field
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache


@dataclass
class Generation:
    ids: list = field(default_factory=list)
    proposed: int = 0
    accepted: int = 0
    blocks: list = field(default_factory=list)
    first_ms: float = 0.0
    latency_ms: float = 0.0
    peak_mib: float = 0.0
    prompt_tokens: int = 0
    ended: bool = False


def matching_prefix(proposals, predictions):
    for index, (guess, actual) in enumerate(zip(proposals, predictions, strict=True)):
        if guess != actual:
            return index
    return len(proposals)


def load_model(path, precision):
    args = dict(torch_dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa",
                local_files_only=True, trust_remote_code=False)
    if precision == "nf4":
        args["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False)
    return AutoModelForCausalLM.from_pretrained(path, **args).eval()


class Engine:
    def __init__(self, directory, precision, assisted):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for these measurements.")
        self.tokenizer = AutoTokenizer.from_pretrained(directory / "target", local_files_only=True)
        self.target = load_model(directory / "target", precision)
        self.draft = None
        if assisted:
            other = AutoTokenizer.from_pretrained(directory / "draft", local_files_only=True)
            if (self.tokenizer.get_vocab() != other.get_vocab() or
                    self.tokenizer.all_special_ids != other.all_special_ids):
                raise ValueError("Draft/target token ID mapping differs.")
            self.draft = load_model(directory / "draft", "fp16")
        self.eos = set(self.target.generation_config.eos_token_id
                       if isinstance(self.target.generation_config.eos_token_id, list)
                       else [self.target.generation_config.eos_token_id])
        self.eos.add(self.tokenizer.eos_token_id)

    def encode(self, messages):
        return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_tensors="pt").to("cuda")

    @torch.inference_mode()
    def generate(self, messages, limit=96, window=4):
        if limit < 1 or window < 1:
            raise ValueError("limit and window must be positive")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        prompt = self.encode(messages)
        r = Generation(prompt_tokens=prompt.shape[-1])
        target_cache = DynamicCache()
        target_first = self.target(prompt, past_key_values=target_cache, logits_to_keep=1).logits[0,-1].argmax().item()

        def emit(tokens):
            for token in tokens:
                if not r.ids and not r.ended:
                    r.first_ms = (perf_counter() - start) * 1000
                if token in self.eos:
                    r.ended = True
                    return True
                r.ids.append(token)
                if len(r.ids) == limit:
                    return True
            return False

        def tensor(tokens):
            return torch.tensor([tokens], device=prompt.device)

        if self.draft is None:
            token = target_first
            while not emit([token]):
                out = self.target(tensor([token]), past_key_values=target_cache, logits_to_keep=1)
                token = out.logits[0,-1].argmax().item()
        else:
            draft_cache = DynamicCache()
            draft_next = self.draft(prompt, past_key_values=draft_cache, logits_to_keep=1).logits[0,-1].argmax().item()
            pending = []
            draft_pending = []
            while len(r.ids) < limit:
                if draft_pending:
                    out = self.draft(tensor(draft_pending), past_key_values=draft_cache, logits_to_keep=1)
                    draft_next = out.logits[0,-1].argmax().item()
                base = prompt.shape[-1] + len(r.ids)
                guesses = [draft_next]
                while len(guesses) < min(window, limit-len(r.ids)) and guesses[-1] not in self.eos:
                    out = self.draft(tensor([guesses[-1]]), past_key_values=draft_cache, logits_to_keep=1)
                    guesses.append(out.logits[0,-1].argmax().item())
                # One target call verifies the entire block, including the previous correction.
                output = self.target(tensor(pending + guesses), past_key_values=target_cache)
                choices = output.logits[0].argmax(dim=-1).tolist()
                if not pending:
                    choices.insert(0, target_first)
                accepted = matching_prefix(guesses, choices[:len(guesses)])
                r.proposed += len(guesses)
                r.accepted += accepted
                r.blocks.append([len(guesses), accepted])
                correction = choices[accepted]  # also the bonus token on a fully accepted block
                if emit(guesses[:accepted] + [correction]):
                    break
                target_cache.crop(base + accepted)
                # Last proposed token has not yet passed through the draft model.
                draft_cache.crop(min(base + accepted, base + len(guesses)-1))
                pending = [correction]
                draft_pending = ([guesses[-1]] if accepted == len(guesses) else []) + pending

        torch.cuda.synchronize()
        r.latency_ms = (perf_counter()-start)*1000
        r.peak_mib = torch.cuda.max_memory_allocated()/2**20
        return r

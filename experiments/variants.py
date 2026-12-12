"""Small variations on engine.py. The published implementation stays untouched."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

from engine import DynamicCache, Generation, matching_prefix, torch


def shallow_draft(model):
    # Create distinct layer objects while sharing immutable weights with the control.
    params = {id(t): t for t in list(model.parameters())+list(model.buffers())}
    result = deepcopy(model, params)
    kept = list(range(8))+list(range(16,24))
    assert result.config.num_hidden_layers == 24
    result.model.layers = torch.nn.ModuleList([result.model.layers[i] for i in kept])
    for index, layer in enumerate(result.model.layers):
        layer.self_attn.layer_idx = index
    result.config.num_hidden_layers = len(kept)
    result.config.layer_types = [model.config.layer_types[i] for i in kept]
    assert len(model.model.layers)==24 and model.model.layers[16].self_attn.layer_idx==16
    assert result.model.layers[8].mlp.up_proj.weight is model.model.layers[16].mlp.up_proj.weight
    return result.eval()


@torch.inference_mode()
def generate(self, messages, limit=128, window=1, *, adaptive=False, cache_type=DynamicCache):
    if limit < 1 or window < 1:
        raise ValueError("limit and window must be positive")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    prompt = self.encode(messages)
    r = Generation(prompt_tokens=prompt.shape[-1])
    target_cache = cache_type()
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
        draft_cache = cache_type()
        draft_next = self.draft(prompt, past_key_values=draft_cache, logits_to_keep=1).logits[0,-1].argmax().item()
        pending = []
        draft_pending = []
        streak = 0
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
            if adaptive:
                streak = streak + 1 if accepted == len(guesses) else 0
                window = 2 if streak >= 2 else 1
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

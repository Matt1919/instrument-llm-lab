"""V3. Read draft IDs once per block, keep the original verifier and rollback."""
from time import perf_counter

from engine import DynamicCache, Generation, matching_prefix, torch


def truncate_eos(ids, eos):
    for i, token in enumerate(ids):
        if token in eos:
            return ids[:i+1]
    return ids


@torch.inference_mode()
def optimized(self, messages, limit=128, window=4):
    if self.draft is None:
        raise ValueError("V3 requires a draft model")
    surplus = 0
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

    draft_cache = DynamicCache()
    out = self.draft(prompt, past_key_values=draft_cache, logits_to_keep=1)
    draft_next = out.logits[0,-1].argmax().view(1, 1)
    pending = []
    draft_pending = []
    while len(r.ids) < limit:
        if draft_pending:
            out = self.draft(tensor(draft_pending), past_key_values=draft_cache, logits_to_keep=1)
            draft_next = out.logits[0,-1].argmax().view(1, 1)
        base = prompt.shape[-1] + len(r.ids)
        block = [draft_next]
        for _ in range(1, min(window, limit-len(r.ids))):
            out = self.draft(block[-1], past_key_values=draft_cache, logits_to_keep=1)
            block.append(out.logits[0,-1].argmax().view(1, 1))
        raw = torch.cat(block, dim=1)[0].tolist()
        guesses = truncate_eos(raw, self.eos)
        surplus += len(raw) - len(guesses)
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
    return r, {"surplus": surplus, "draft_reads": len(r.blocks)}

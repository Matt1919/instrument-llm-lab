"""V1 only. Same greedy decisions and cache updates as engine.Engine.generate."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from time import perf_counter

from engine import DynamicCache, Generation, matching_prefix, torch


class Meter:
    def __init__(self, trace=False):
        self.trace = trace
        self.samples = []
        self.parts = defaultdict(float)

    @contextmanager
    def phase(self, name):
        label = torch.profiler.record_function("stage/" + name) if self.trace else nullcontext()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        with label:
            a.record()
            t = perf_counter()
            yield
            ms = (perf_counter() - t) * 1000
            b.record()
        self.samples.append((name, ms, a, b))

    @contextmanager
    def part(self, name, field):
        t = perf_counter()
        yield
        self.parts[name + "/" + field] += (perf_counter() - t) * 1000

    def results(self):
        # Called after generate's final synchronization. Do not sum event and wall times.
        stats = defaultdict(lambda: dict(wall_ms=0, stream_ms=0, calls=0))
        for name, ms, a, b in self.samples:
            stats[name]["wall_ms"] += ms
            stats[name]["stream_ms"] += a.elapsed_time(b)
            stats[name]["calls"] += 1
        return dict(phases=stats, subintervals_ms=self.parts)


@torch.inference_mode()
def measure(self, meter, messages, limit=96, window=4):
    if limit < 1 or window < 1:
        raise ValueError("limit and window must be positive")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with meter.phase('encode'):
        prompt = self.encode(messages)
    r = Generation(prompt_tokens=prompt.shape[-1])
    target_cache = DynamicCache()
    with meter.phase('target_prefill'):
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
            with meter.phase('solo_step'):
                with meter.part('solo_step', 'upload'):
                    tokens = tensor([token])
                out = self.target(tokens, past_key_values=target_cache, logits_to_keep=1)
                with meter.part('solo_step', 'select_and_read'):
                    token = out.logits[0,-1].argmax().item()
    else:
        draft_cache = DynamicCache()
        with meter.phase('draft_prefill'):
            draft_next = self.draft(prompt, past_key_values=draft_cache, logits_to_keep=1).logits[0,-1].argmax().item()
        pending = []
        draft_pending = []
        while len(r.ids) < limit:
            if draft_pending:
                with meter.phase('draft_resume'):
                    with meter.part('draft_resume', 'upload'):
                        tokens = tensor(draft_pending)
                    out = self.draft(tokens, past_key_values=draft_cache, logits_to_keep=1)
                    with meter.part('draft_resume', 'select_and_read'):
                        draft_next = out.logits[0,-1].argmax().item()
            base = prompt.shape[-1] + len(r.ids)
            guesses = [draft_next]
            while len(guesses) < min(window, limit-len(r.ids)) and guesses[-1] not in self.eos:
                with meter.phase('draft_next'):
                    with meter.part('draft_next', 'upload'):
                        tokens = tensor([guesses[-1]])
                    out = self.draft(tokens, past_key_values=draft_cache, logits_to_keep=1)
                    with meter.part('draft_next', 'select_and_read'):
                        guesses.append(out.logits[0,-1].argmax().item())
            # One target call verifies the entire block, including the previous correction.
            with meter.phase('verify'):
                with meter.part('verify', 'upload'):
                    tokens = tensor(pending + guesses)
                output = self.target(tokens, past_key_values=target_cache)
                with meter.part('verify', 'select_and_read'):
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
            with meter.phase('crop'):
                target_cache.crop(base + accepted)
                # Last proposed token has not yet passed through the draft model.
                draft_cache.crop(min(base + accepted, base + len(guesses)-1))
            pending = [correction]
            draft_pending = ([guesses[-1]] if accepted == len(guesses) else []) + pending

    torch.cuda.synchronize()
    r.latency_ms = (perf_counter()-start)*1000
    r.peak_mib = torch.cuda.max_memory_allocated()/2**20
    return r

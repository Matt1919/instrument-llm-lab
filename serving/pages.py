"""Fixed-size KV pages. Index 0 is a normal slot, never a padding sentinel."""
from collections import deque


class PageTable:
    def __init__(self, pages, size):
        if type(pages) is not int or type(size) is not int or min(pages, size) < 1:
            raise ValueError("Positive page count and size required")
        self.size, self.count = size, pages
        self.free = deque(range(pages))
        self.blocks, self.length = {}, {}
        self.peak_slots = self.peak_waste = self.reuses = 0
        self.used = set()

    def append(self, key, count):
        if type(count) is not int or count < 1:
            raise ValueError("Empty append")
        start = self.length.get(key, 0)
        end = start + count
        need = (end + self.size - 1) // self.size - len(self.blocks.get(key, ()))
        if need > len(self.free):
            raise MemoryError("KV pool exhausted")
        blocks = self.blocks.setdefault(key, [])
        for _ in range(need):
            page = self.free.popleft()
            self.reuses += int(page in self.used)
            self.used.add(page)
            blocks.append(page)
        self.length[key] = end
        slots = (self.count - len(self.free)) * self.size
        self.peak_slots = max(slots, self.peak_slots)
        self.peak_waste = max(slots - sum(self.length.values()), self.peak_waste)
        return [blocks[i // self.size] * self.size + i % self.size for i in range(start, end)]

    def slots(self, key):
        return [p * self.size + j for p in self.blocks[key] for j in range(self.size)][:self.length[key]]

    def release(self, key):
        self.free.extend(self.blocks.pop(key))
        del self.length[key]

    def check(self):
        pages = list(self.free)
        for key, owner in self.blocks.items():
            assert len(owner) == (self.length[key] + self.size - 1) // self.size
            pages.extend(owner)
        assert self.blocks.keys() == self.length.keys()
        assert sorted(pages) == list(range(self.count))

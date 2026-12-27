"""Skill snapshots and the raw-sample rehearsal memory."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


class SkillMemory:
    """Bounded store of independent weight snapshots, plus class -> skill."""

    def __init__(self, max_skills=200):
        if max_skills < 1:
            raise ValueError("max_skills must be positive")
        self.max_skills = max_skills
        self.states: list[dict] = []
        self.classes: list[set[int]] = []
        self.class_to_skill: dict[int, int] = {}

    def add(self, state, class_id):
        if len(self.states) >= self.max_skills:
            raise RuntimeError(f"skill memory is at capacity ({self.max_skills})")
        self.states.append(state)
        self.classes.append(set())
        self.assign(len(self.states) - 1, class_id)
        return len(self.states) - 1

    def assign(self, skill, class_id):
        if self.class_to_skill.setdefault(class_id, skill) != skill:
            raise RuntimeError(f"class {class_id} already belongs to another skill")
        self.classes[skill].add(class_id)

    def __len__(self):
        return len(self.states)


class SampleMemory:
    """(x, y) rehearsal memory.

    retention="per_chunk": the original skill-memory 0.1.4 behaviour. Keep up to
        `per_class` samples of each class from EVERY call to `add`. NOT a fixed
        budget: with chunks of 10 it keeps the whole stream.

    retention="total": at most `total` samples, split evenly over seen classes.
    retention="per_class": at most `per_class` samples per class.
    """

    def __init__(self, retention="total", per_class=20, total=2000, seed=0):
        if retention not in ("per_chunk", "per_class", "total"):
            raise ValueError(f"unknown retention {retention!r}")
        if per_class < 1 or total < 1:
            raise ValueError("per_class and total must be positive")
        self.retention, self.per_class, self.total = retention, per_class, total
        self.rng = np.random.default_rng(seed)
        self.items: dict[int, list[np.ndarray]] = defaultdict(list)
        self.seen: dict[int, int] = defaultdict(int)

    def add(self, x, class_id):
        kept = self.items[class_id]
        if self.retention == "per_chunk":
            if len(x) > self.per_class:
                x = x[self.rng.permutation(len(x))[:self.per_class]]
            kept.extend(np.array(s) for s in x)
            self.seen[class_id] += len(x)
            return
        cap = self.per_class
        if self.retention == "total":
            n = len(self.items)
            if n > self.total:
                raise RuntimeError("total memory is smaller than the number of classes")
            cap = self.total // n
            for other in self.items.values():
                while len(other) > cap:
                    other.pop(int(self.rng.integers(len(other))))
        for sample in x:
            self.seen[class_id] += 1
            if len(kept) < cap:
                kept.append(np.array(sample))
            else:
                slot = int(self.rng.integers(self.seen[class_id]))
                if slot < cap:
                    kept[slot] = np.array(sample)

    def arrays(self):
        classes = sorted(c for c in self.items if self.items[c])
        x = np.stack([s for c in classes for s in self.items[c]])
        y = np.concatenate([np.full(len(self.items[c]), c) for c in classes])
        return x, y.astype(np.int64)

    def __len__(self):
        return sum(len(v) for v in self.items.values())

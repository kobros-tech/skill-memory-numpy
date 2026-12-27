# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Skill snapshots and the raw-sample rehearsal memory."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .errors import CapacityError
from .interface import copy_state

RETENTIONS = ("total", "per_class", "per_chunk")


def positive_int(name: str, value: object) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


class SkillMemory:
    """Bounded store of independent model states, plus class -> skill."""

    def __init__(self, max_skills: int = 200):
        self.max_skills = positive_int("max_skills", max_skills)
        self.states: list[dict[str, np.ndarray]] = []
        self.classes: list[set[int]] = []
        self.class_to_skill: dict[int, int] = {}

    def add(self, state: Mapping[str, np.ndarray], class_id: int) -> int:
        """Store a copy of ``state`` as a new skill owning ``class_id``."""
        if len(self.states) >= self.max_skills:
            raise CapacityError(f"skill memory is at capacity ({self.max_skills})")
        if class_id in self.class_to_skill:
            raise RuntimeError(f"class {class_id} already belongs to another skill")
        self.states.append(copy_state(state))
        self.classes.append(set())
        self.assign(len(self.states) - 1, class_id)
        return len(self.states) - 1

    def assign(self, skill: int, class_id: int) -> None:
        if self.class_to_skill.setdefault(class_id, skill) != skill:
            raise RuntimeError(f"class {class_id} already belongs to another skill")
        self.classes[skill].add(class_id)

    def update(self, skill: int, state: Mapping[str, np.ndarray]) -> None:
        self.states[skill] = copy_state(state)

    def get(self, skill: int) -> dict[str, np.ndarray]:
        """A copy of the stored state."""
        return copy_state(self.states[skill])

    def nbytes(self) -> int:
        """Array bytes of all stored states, without Python object overhead."""
        return sum(v.nbytes for state in self.states for v in state.values())

    def snapshot(self) -> tuple:
        # Stored arrays are replaced, never edited, so shallow copies suffice.
        return (
            list(self.states),
            [set(c) for c in self.classes],
            dict(self.class_to_skill),
        )

    def restore(self, snapshot: tuple) -> None:
        self.states, self.classes, self.class_to_skill = snapshot

    def __len__(self) -> int:
        return len(self.states)


class SampleMemory:
    """Rehearsal memory of raw samples, grouped by class.

    retention="total": at most ``total`` samples, split evenly over seen classes.
    retention="per_class": at most ``per_class`` samples per class.
    retention="per_chunk": up to ``per_class`` samples of each class from EVERY
        call to ``add``. This is NOT bounded: it grows with the stream.
    """

    def __init__(
        self,
        retention: str = "total",
        per_class: int = 20,
        total: int = 2000,
        seed: int | None = 0,
    ):
        if retention not in RETENTIONS:
            raise ValueError(
                f"unknown retention {retention!r}, use one of {RETENTIONS}"
            )
        self.retention = retention
        self.per_class = positive_int("per_class", per_class)
        self.total = positive_int("total", total)
        self.rng = np.random.default_rng(seed)
        self.items: dict[int, list[np.ndarray]] = {}
        self.seen: dict[int, int] = {}

    def check_room(self, class_ids: set[int]) -> None:
        """Raise before anything changes if ``class_ids`` cannot all be held."""
        n = len(self.items.keys() | class_ids)
        if self.retention == "total" and n > self.total:
            raise CapacityError(
                f"total memory of {self.total} is smaller than {n} classes"
            )

    def add(self, x: np.ndarray, class_id: int) -> None:
        if not len(x):
            return
        self.check_room({class_id})
        kept = self.items.setdefault(class_id, [])
        self.seen.setdefault(class_id, 0)
        if self.retention == "per_chunk":
            if len(x) > self.per_class:
                x = x[self.rng.permutation(len(x))[: self.per_class]]
            kept.extend(np.array(s) for s in x)
            self.seen[class_id] += len(x)
            return
        cap = self.per_class
        if self.retention == "total":
            cap = self.total // len(self.items)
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

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """All stored samples and labels, ordered by class id."""
        if not self.items:
            raise RuntimeError("the sample memory is empty")
        classes = sorted(self.items)
        x = np.stack([s for c in classes for s in self.items[c]])
        y = np.concatenate([np.full(len(self.items[c]), c) for c in classes])
        return x, y.astype(np.int64)

    def draw(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """``n`` samples with replacement, without copying the whole memory."""
        if not self.items:
            raise RuntimeError("the sample memory is empty")
        classes = sorted(self.items)
        ends = np.cumsum([len(self.items[c]) for c in classes])
        picks = rng.integers(ends[-1], size=n)
        where = np.searchsorted(ends, picks, side="right")
        x = np.stack(
            [
                self.items[classes[k]][i - (ends[k - 1] if k else 0)]
                for i, k in zip(picks, where)
            ]
        )
        return x, np.array([classes[k] for k in where], np.int64)

    def snapshot(self) -> tuple:
        items = {c: list(v) for c, v in self.items.items()}
        return items, dict(self.seen), self.rng.bit_generator.state

    def restore(self, snapshot: tuple) -> None:
        self.items, self.seen, self.rng.bit_generator.state = snapshot

    def __len__(self) -> int:
        return sum(len(v) for v in self.items.values())

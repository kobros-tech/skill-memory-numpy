# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The raw-sample rehearsal memory."""

from __future__ import annotations

import numpy as np

from .errors import CapacityError

RETENTIONS = ("total", "per_class", "per_chunk")


def positive_int(name: str, value: object) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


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

# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from skill_memory import CapacityError
from skill_memory.memory import SampleMemory


def filled(retention, **kwargs):
    memory = SampleMemory(retention, **kwargs)
    for c in range(4):
        for i in range(20):
            memory.add(np.full((10, 2), c * 1000 + i), c)
    return memory


def test_bounded_retention_respects_budget():
    assert len(filled("per_class", per_class=5)) == 20
    assert len(filled("total", total=12)) == 12
    assert len(filled("per_chunk", per_class=20)) == 800


@pytest.mark.parametrize("retention", ["total", "per_class", "per_chunk"])
def test_samples_stay_with_their_class(retention):
    x, y = filled(retention, per_class=5, total=12).arrays()
    np.testing.assert_array_equal(x[:, 0] // 1000, y)


def test_draw_matches_indexing_the_full_arrays():
    memory = filled("total", total=13)
    x, y = memory.arrays()
    bx, by = memory.draw(np.random.default_rng(1), 50)
    pick = np.random.default_rng(1).integers(len(y), size=50)
    np.testing.assert_array_equal(bx, x[pick])
    np.testing.assert_array_equal(by, y[pick])


def test_stored_samples_are_copies():
    memory, x = SampleMemory(), np.zeros((2, 3))
    memory.add(x, 0)
    x += 1
    assert not memory.arrays()[0].any()


def test_too_many_classes_leaves_memory_usable():
    memory = SampleMemory("total", total=2)
    memory.add(np.zeros((4, 2)), 0)
    memory.add(np.zeros((4, 2)), 1)
    with pytest.raises(CapacityError):
        memory.add(np.zeros((4, 2)), 2)
    memory.add(np.zeros((4, 2)), 0)
    assert len(memory) == 2 and sorted(memory.items) == [0, 1]


def test_snapshot_and_restore():
    memory = filled("total", total=12)
    saved, before = memory.snapshot(), memory.arrays()[0]
    memory.add(np.ones((10, 2)), 0)
    memory.restore(saved)
    np.testing.assert_array_equal(memory.arrays()[0], before)


def test_empty_memory():
    memory = SampleMemory()
    memory.add(np.zeros((0, 2)), 0)
    assert len(memory) == 0
    with pytest.raises(RuntimeError):
        memory.arrays()
    with pytest.raises(RuntimeError):
        memory.draw(np.random.default_rng(0), 1)


@pytest.mark.parametrize(
    "kwargs",
    [{"retention": "all"}, {"per_class": 0}, {"total": -1}, {"total": 2.5}],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SampleMemory(**kwargs)

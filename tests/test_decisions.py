# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The REUSE/SCRATCH rule, and the probe's shortcuts.

PRESERVED: decisions, skill states, random streams and predictions equal those
of a full probe (``FullProbe`` below, the probe as it was before the shortcuts).
CHANGED: models are no longer run where the result cannot matter.
"""

import numpy as np
import pytest
from conftest import FACTORIES, NearestMean, chunk

from skill_memory import MLP, SkillMemoryLearner
from skill_memory.decision import find_best_skill


class FullProbe(SkillMemoryLearner):
    """Reference: scores every skill and checks every shortlisted old class."""

    def _probe(self, c, xc):
        if not len(self.skills):
            return []
        new_x = self._train_inputs(xc[: self.probe_size], self.skill_rng)
        candidates = []
        for skill in range(len(self.skills)):
            self._worker.set_state(self.skills.get(skill))
            score, accuracy = self._score(new_x, c)
            candidates.append(
                {
                    "skill": skill,
                    "new_score": score,
                    "new_accuracy": accuracy,
                    "chance": 0.0,
                }
            )
        candidates.sort(key=lambda r: (r["new_score"], r["new_accuracy"]), reverse=True)
        results = []
        for r in candidates[: self.max_candidates]:
            old = sorted(self.skills.classes[r["skill"]])
            if not all(o in self.completed_classes for o in old):
                continue
            self._worker.set_state(self.skills.get(r["skill"]))
            accuracies = []
            for o in old:
                stored = self.memory.items[o]
                pick = self.skill_rng.permutation(len(stored))[: self.probe_size]
                inputs = self._train_inputs(
                    np.stack([stored[i] for i in pick]), self.skill_rng
                )
                accuracies.append(self._score(inputs, o)[1])
            results.append({**r, "old_accuracy": min(accuracies)})
        return results


class SharedFit(NearestMean):
    """Any trained state answers every class well, so REUSE really happens."""

    def logits(self, x):
        out = np.zeros((len(x), 4))
        if self.counts.any():
            rows = x.reshape(len(x), -1).mean(1).astype(int).clip(0, 3)
            out[np.arange(len(x)), rows] = 20.0
        return out


def noisy(x, rng):
    return x + rng.normal(0, 0.01, x.shape)


def run(cls, factory, **settings):
    learner = cls(factory, augment=noisy, preprocess=lambda x: x, **settings)
    for task in ((0,), (1,), (2, 3)):
        for c in (*task, task[0]):
            learner.learn_chunk(*chunk(c))
        learner.end_experience()
    return learner


def assert_same(a, b):
    assert a.decisions == b.decisions
    assert a.skills.classes == b.skills.classes
    for left, right in zip(a.skills.states, b.skills.states, strict=True):
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
    assert a.skill_rng.bit_generator.state == b.skill_rng.bit_generator.state


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("floor", [0.9, None])
@pytest.mark.parametrize("name", [*sorted(FACTORIES), "shared_fit"])
def test_same_results_as_a_full_probe(name, floor):
    factory = FACTORIES.get(name, lambda rng: SharedFit())
    a, b = (
        run(cls, factory, score_floor=floor) for cls in (SkillMemoryLearner, FullProbe)
    )
    assert_same(a, b)
    test = np.concatenate([chunk(c, seed=9)[0] for c in range(4)])
    np.testing.assert_array_equal(a.predict(test), b.predict(test))


def test_shared_fit_reaches_reuse():
    """Guards the comparison above against only ever seeing SCRATCH."""
    learner = run(SkillMemoryLearner, lambda rng: SharedFit(), score_floor=None)
    first = {c: d for c, d, _ in reversed(learner.decisions)}
    assert "reuse" in first.values()


def count_scored(learner, monkeypatch, result):
    """Probe class 2 against one finished skill; return the classes scored."""
    learner.learn_chunk(*chunk(0))
    learner.end_experience()
    learner.learn_chunk(*chunk(1))  # unfinished: never eligible
    scored = []

    def score(x, c):
        scored.append(c)
        return result if c == 2 else (1.0, 1.0)

    monkeypatch.setattr(learner, "_score", score)
    learner._probe(2, chunk(2)[0])
    return scored


@pytest.mark.parametrize(
    "result, safety_runs",
    [((0.95, 1.0), True), ((0.9, 1.0), False), ((0.95, 0.0), False)],
)
def test_old_classes_are_checked_only_if_a_skill_can_win(
    monkeypatch, result, safety_runs
):
    learner = SkillMemoryLearner(lambda rng: NearestMean())
    scored = count_scored(learner, monkeypatch, result)
    assert scored == [2, 2] + [0] * safety_runs


def test_nothing_is_scored_without_a_finished_skill(monkeypatch):
    learner = SkillMemoryLearner(lambda rng: NearestMean())
    learner.learn_chunk(*chunk(0))
    monkeypatch.setattr(learner, "_score", lambda x, c: pytest.fail("scored"))
    assert learner._probe(1, chunk(1)[0]) == []


def result(skill, score, accuracy=1.0, old=1.0):
    return {
        "skill": skill,
        "new_score": score,
        "new_accuracy": accuracy,
        "old_accuracy": old,
        "chance": 0.0,
    }


def test_candidate_selection():
    low = result(1, 0.2, accuracy=0.1)
    assert find_best_skill([low, result(0, 0.99)])["skill"] == 0
    assert find_best_skill([result(0, 0.99), result(1, 0.99)]) is None  # a tie
    unsafe = result(0, 0.99, old=0.0)
    assert find_best_skill([unsafe, low], score_floor=None)["skill"] == 1
    assert find_best_skill([unsafe, low]) is None


def test_a_skill_that_fails_on_old_classes_is_not_reused(monkeypatch):
    learner = SkillMemoryLearner(lambda rng: NearestMean())
    learner.learn_chunk(*chunk(0))
    learner.end_experience()
    monkeypatch.setattr(
        learner, "_score", lambda x, c: (0.99, 1.0) if c == 1 else (0.0, 0.0)
    )
    learner.learn_chunk(*chunk(1))
    assert learner.decisions[-1] == (1, "scratch", 1)


def test_decisions_are_deterministic():
    a, b = (run(SkillMemoryLearner, FACTORIES["mlp"]) for _ in range(2))
    assert_same(a, b)


def test_default_floor_gives_scratch_for_new_classes_of_a_gradient_model():
    """Characterisation, not a requirement: a skill that never saw a class gives
    it a low probability, so the default ``score_floor`` is not reached."""
    learner = run(SkillMemoryLearner, lambda rng: MLP(64, 4, hidden=16, rng=rng))
    first = {c: d for c, d, _ in reversed(learner.decisions)}
    assert set(first.values()) == {"scratch"}

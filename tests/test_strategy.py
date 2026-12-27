# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Strategy behaviour: skills, tasks, learning, prediction, errors."""

import numpy as np
import pytest
from conftest import FACTORIES, NearestMean, chunk

from skill_memory import MLP, CapacityError, ERLearner, SkillMemoryLearner
from skill_memory.decision import find_best_skill

STRATEGIES = [SkillMemoryLearner, ERLearner]


def mean_factory(rng):
    return NearestMean()


def test_decision_requires_old_class_safety():
    good = {
        "skill": 0,
        "chance": 0.0,
        "old_accuracy": 1.0,
        "new_score": 0.99,
        "new_accuracy": 1.0,
    }
    assert find_best_skill([good])["skill"] == 0
    assert find_best_skill([{**good, "old_accuracy": 0.01}]) is None
    assert find_best_skill([]) is None


def test_scratch_starts_from_the_initial_state():
    class Frozen(NearestMean):
        def learn(self, x, y, *, classes=None):
            pass

    learner = SkillMemoryLearner(lambda rng: Frozen())
    learner.learn_chunk(*chunk(0))
    learner.learn_chunk(*chunk(1))
    assert [d[1] for d in learner.decisions] == ["scratch", "scratch"]
    assert all(not state["counts"].any() for state in learner.skills.states)


@pytest.mark.parametrize("mutable", [True, False])
def test_known_class_reuses_its_skill(mutable):
    learner = SkillMemoryLearner(mean_factory, reuse_is_mutable=mutable)
    learner.learn_chunk(*chunk(0))
    before = learner.skills.get(0)["counts"]
    learner.learn_chunk(*chunk(0, seed=1))
    assert learner.decisions == [(0, "scratch", 0), (0, "reuse", 0)]
    changed = not np.array_equal(before, learner.skills.get(0)["counts"])
    assert changed is mutable and len(learner.skills) == 1


class SameAnswer(NearestMean):
    """Every trained skill fits every class, so reuse depends on the rules."""

    def logits(self, x):
        out = np.full((len(x), 4), -20.0)
        if self.counts.any():
            out[:] = 20.0
        return out


def test_new_class_reuses_a_skill_only_after_a_task_boundary(monkeypatch):
    learner = SkillMemoryLearner(lambda rng: SameAnswer(), score_floor=None)
    learner.learn_chunk(*chunk(0))
    monkeypatch.setattr(learner, "_score", lambda x, c: (0.9, 1.0))
    learner.learn_chunk(*chunk(1))
    assert learner.decisions[-1] == (1, "scratch", 1)

    learner = SkillMemoryLearner(lambda rng: SameAnswer(), score_floor=None)
    learner.learn_chunk(*chunk(0))
    learner.end_experience()
    assert learner.completed_classes == {0} and learner.current_classes == set()
    monkeypatch.setattr(learner, "_score", lambda x, c: (0.9, 1.0))
    learner.learn_chunk(*chunk(1))
    assert learner.decisions[-1] == (1, "reuse", 0)
    assert learner.skills.classes == [{0, 1}]


@pytest.mark.parametrize("cap, checked", [(5, 5), (None, 7), (2, 2)])
def test_safety_candidate_limit(cap, checked, monkeypatch):
    learner = SkillMemoryLearner(
        lambda rng: MLP(64, 8, rng=rng), max_safety_candidates=cap
    )
    x = np.ones((4, 64))
    for c in range(7):
        learner.skills.add(learner._initial_state, c)
        learner.memory.add(x, c)
        learner.completed_classes.add(c)
    monkeypatch.setattr(learner, "_score", lambda x, c: (0.99, 1.0))
    assert len(learner._probe(7, x)) == checked


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("retention", ["total", "per_class", "per_chunk"])
def test_skills_do_not_affect_predictions(factory, retention):
    learners = [
        SkillMemoryLearner(
            factory, retention=retention, per_class=5, total=12, use_skills=flag
        )
        for flag in (True, False)
    ]
    test = np.concatenate([chunk(c, seed=9)[0] for c in range(4)])
    for learner in learners:
        for c in range(4):
            learner.learn_chunk(*chunk(c))
            learner.end_experience()
    a, b = learners
    assert len(a.skills) > 0 and len(b.skills) == 0
    np.testing.assert_array_equal(a.predict(test), b.predict(test))
    for key, value in a.model.get_state().items():
        np.testing.assert_array_equal(value, b.model.get_state()[key])


def test_predicting_midstream_does_not_change_later_models():
    a, b = (SkillMemoryLearner(FACTORIES["softmax"]) for _ in range(2))
    for c in range(4):
        a.learn_chunk(*chunk(c))
        b.learn_chunk(*chunk(c))
        a.predict(chunk(c)[0])
    a.consolidate()
    b.consolidate()
    np.testing.assert_array_equal(a.model.w, b.model.w)
    model = a.model
    assert a.consolidate().model is model  # nothing changed: not retrained
    a.learn_chunk(*chunk(0))
    assert a.model is None


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_predicts_only_seen_classes(strategy):
    learner = strategy(mean_factory)
    with pytest.raises(RuntimeError, match="nothing learned"):
        learner.predict(np.zeros((1, 64)))
    learner.learn_chunk(*chunk(2))
    assert set(learner.predict(np.random.default_rng(0).random((5, 64)) * 4)) == {2}
    assert learner.predict(np.empty((0, 64))).shape == (0,)


def test_er_learns_and_keeps_short_chunks():
    learner = ERLearner(mean_factory, batch_size=10)
    learner.learn_chunk(*chunk(0, n=3))
    assert learner.stats()["samples_retained"] == 3
    assert learner.predict(chunk(0)[0]).tolist() == [0, 0, 0, 0]


def test_augment_trains_and_preprocess_predicts():
    calls = []

    def augment(x, rng):
        calls.append("augment")
        return x / 10

    def preprocess(x):
        calls.append("preprocess")
        return x / 10

    with pytest.raises(ValueError, match="preprocess"):
        SkillMemoryLearner(mean_factory, augment=augment)
    learner = ERLearner(mean_factory, augment=augment, preprocess=preprocess)
    learner.learn_chunk(*chunk(0))
    assert set(calls) == {"augment"}
    calls.clear()
    learner.predict(chunk(0)[0])
    assert calls == ["preprocess"]
    assert learner.memory.arrays()[0].max() > 0.5  # raw samples are stored


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "x, y",
    [
        (np.zeros((0, 64)), np.zeros(0, int)),
        (np.zeros((2, 64)), np.zeros(3, int)),
        (np.zeros((2, 64)), np.zeros((2, 1), int)),
        (np.zeros((2, 64)), np.array([0.0, 1.0])),
        (np.zeros((2, 64)), np.array([0, 4])),
        (np.zeros((2, 64)), np.array([-1, 0])),
        (np.full((2, 64), np.nan), np.array([0, 1])),
        (np.float64(1), np.array([0])),
    ],
)
def test_invalid_batches_are_rejected(strategy, x, y):
    learner = strategy(mean_factory)
    with pytest.raises(ValueError):
        learner.learn_chunk(x, y)
    assert learner.samples_seen == 0 and len(learner.memory) == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_sample_shape_is_fixed(strategy):
    learner = strategy(mean_factory)
    learner.learn_chunk(*chunk(0))
    with pytest.raises(ValueError, match="shape"):
        learner.learn_chunk(np.zeros((2, 63)), np.array([0, 0]))
    with pytest.raises(ValueError, match="shape"):
        learner.predict(np.zeros((2, 63)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"skill_epochs": 0},
        {"probe_size": 0},
        {"max_safety_candidates": 0},
        {"forgetting_margin": np.nan},
        {"score_floor": 2},
        {"max_skills": 0},
        {"retention": "everything"},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SkillMemoryLearner(mean_factory, **kwargs)


def both(a, b):
    return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])


def test_full_skill_store_rolls_back_the_whole_chunk():
    learner = SkillMemoryLearner(mean_factory, max_skills=2)
    learner.learn_chunk(*chunk(0))
    rng_state = learner.skill_rng.bit_generator.state
    with pytest.raises(CapacityError):
        learner.learn_chunk(*both(chunk(1), chunk(2)))  # class 1 fits, 2 does not
    assert len(learner.skills) == 1 and len(learner.decisions) == 1
    assert sorted(learner.memory.items) == [0] and learner.seen_classes == {0}
    assert learner.samples_seen == 4
    assert learner.skill_rng.bit_generator.state == rng_state
    learner.learn_chunk(*chunk(1))
    assert len(learner.skills) == 2


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_full_sample_memory_changes_nothing(strategy):
    learner = strategy(mean_factory, total=1)
    learner.learn_chunk(*chunk(0))
    with pytest.raises(CapacityError):
        learner.learn_chunk(*chunk(1))
    learner.learn_chunk(*chunk(0))
    assert learner.samples_seen == 8


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_model_failure_rolls_back(strategy):
    class Failing(NearestMean):
        fail = False

        def learn(self, x, y, *, classes=None):
            super().learn(x, y)
            if Failing.fail:
                raise ArithmeticError("diverged")

    learner = strategy(lambda rng: Failing())
    learner.learn_chunk(*chunk(0))
    before = learner.predict(chunk(0)[0])
    Failing.fail = True
    with pytest.raises(ArithmeticError):
        learner.learn_chunk(*chunk(1))
    assert learner.samples_seen == 4 and sorted(learner.memory.items) == [0]
    Failing.fail = False
    np.testing.assert_array_equal(before, learner.predict(chunk(0)[0]))
    if strategy is ERLearner:
        assert learner.model.counts[1] == 0

# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Strategy behaviour: learning, prediction, errors."""

import numpy as np
import pytest
from conftest import FACTORIES, NearestMean, chunk

from skill_memory import CapacityError, ERLearner, RetrainLearner

STRATEGIES = [RetrainLearner, ERLearner]


def mean_factory(rng):
    return NearestMean()


def test_predicting_midstream_does_not_change_later_models():
    a, b = (RetrainLearner(FACTORIES["softmax"]) for _ in range(2))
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
        RetrainLearner(mean_factory, augment=augment)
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
        {"retention": "everything"},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        RetrainLearner(mean_factory, **kwargs)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_full_sample_memory_changes_nothing(strategy):
    learner = strategy(mean_factory, total=1)
    learner.learn_chunk(*chunk(0))
    with pytest.raises(CapacityError):
        learner.learn_chunk(*chunk(1))
    learner.learn_chunk(*chunk(0))
    assert learner.samples_seen == 8


class Failing(NearestMean):
    fail = False

    def learn(self, x, y, *, classes=None):
        super().learn(x, y)
        if Failing.fail:
            raise ArithmeticError("diverged")


def test_er_model_failure_rolls_back(monkeypatch):
    learner = ERLearner(lambda rng: Failing())
    learner.learn_chunk(*chunk(0))
    before = learner.predict(chunk(0)[0])
    monkeypatch.setattr(Failing, "fail", True)
    with pytest.raises(ArithmeticError):
        learner.learn_chunk(*chunk(1))
    assert learner.samples_seen == 4 and sorted(learner.memory.items) == [0]
    assert learner.model.counts[1] == 0
    np.testing.assert_array_equal(before, learner.predict(chunk(0)[0]))


def test_failed_retraining_can_be_retried(monkeypatch):
    learner = RetrainLearner(lambda rng: Failing())
    learner.learn_chunk(*chunk(0))
    monkeypatch.setattr(Failing, "fail", True)
    with pytest.raises(ArithmeticError):
        learner.consolidate()
    assert learner.model is None
    monkeypatch.setattr(Failing, "fail", False)
    assert learner.predict(chunk(0)[0]).tolist() == [0, 0, 0, 0]


def two_experiences(**settings):
    learner = RetrainLearner(lambda rng: NearestMean(), epochs=1, **settings)
    learner.learn_chunk(*chunk(0))
    learner.consolidate()
    first = learner.model
    learner.learn_chunk(*chunk(1))
    learner.consolidate()
    return learner, first


def test_warm_start_continues_from_the_previous_classifier():
    cold, _ = two_experiences()
    warm, first = two_experiences(warm_start=True)
    # NearestMean counts every sample it has learned from
    assert cold.model.counts.tolist() == [4, 4, 0, 0]
    assert warm.model.counts.tolist() == [8, 4, 0, 0]
    assert warm.model is not first and first.counts.tolist() == [4, 0, 0, 0]
    warm.predict(chunk(0)[0])
    assert warm.model.counts.tolist() == [8, 4, 0, 0]  # nothing new, no training


def test_warm_start_keeps_the_previous_classifier_on_failure(monkeypatch):
    learner = RetrainLearner(lambda rng: Failing(), warm_start=True, epochs=1)
    learner.learn_chunk(*chunk(0))
    learner.consolidate()
    learner.learn_chunk(*chunk(1))
    monkeypatch.setattr(Failing, "fail", True)
    with pytest.raises(ArithmeticError):
        learner.consolidate()
    monkeypatch.setattr(Failing, "fail", False)
    assert learner.consolidate().model.counts.tolist() == [8, 4, 0, 0]

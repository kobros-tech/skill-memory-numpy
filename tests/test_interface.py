# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The strategy/model contract."""

import ast
from pathlib import Path

import numpy as np
import pytest
from conftest import NearestMean, SoftmaxRegression, chunk, toy_benchmark

import skill_memory
from skill_memory import (
    ERLearner,
    Model,
    SkillMemoryLearner,
    Strategy,
    check_model,
    run_protocol,
)

X = np.random.default_rng(0).random((8, 64))
Y = np.arange(8) % 4


def test_every_model_satisfies_the_contract(factory):
    assert isinstance(factory(np.random.default_rng(0)), Model)
    check_model(factory, X, Y)


@pytest.mark.parametrize("strategy", [SkillMemoryLearner, ERLearner])
def test_same_strategy_runs_every_model(factory, strategy):
    bm = toy_benchmark()
    learner = strategy(
        factory, total=80, augment=bm.augment, preprocess=bm.normalize, seed=1
    )
    assert isinstance(learner, Strategy)
    result = run_protocol(learner, bm, log=lambda _: None)
    assert result["final_accuracy"] > 0.7  # chance is 0.25
    assert result["samples_retained"] == 80


@pytest.mark.parametrize("strategy", [SkillMemoryLearner, ERLearner])
def test_same_seed_gives_same_predictions(factory, strategy):
    bm = toy_benchmark()
    runs = []
    for _ in range(2):
        learner = strategy(
            factory, total=40, augment=bm.augment, preprocess=bm.normalize, seed=2
        )
        run_protocol(learner, bm, log=lambda _: None)
        runs.append(learner.predict(bm.x_test))
    np.testing.assert_array_equal(*runs)


@pytest.mark.parametrize("module", ["learner", "memory", "decision", "interface"])
def test_strategy_code_does_not_import_a_model(module):
    path = Path(skill_memory.__file__).with_name(f"{module}.py")
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "nn"
        if isinstance(node, ast.Import):
            assert all("nn" not in a.name.split(".") for a in node.names)


class OnlyContract:
    """Hides every attribute a strategy is not allowed to use."""

    __slots__ = ("_model",)

    def __init__(self, model):
        self._model = model

    num_classes = property(lambda self: self._model.num_classes)

    def learn(self, x, y, *, classes=None):
        self._model.learn(x, y, classes=classes)

    def logits(self, x):
        return self._model.logits(x)

    def get_state(self):
        return self._model.get_state()

    def set_state(self, state):
        self._model.set_state(state)


@pytest.mark.parametrize("strategy", [SkillMemoryLearner, ERLearner])
def test_strategies_use_only_the_declared_members(factory, strategy):
    learner = strategy(lambda rng: OnlyContract(factory(rng)))
    for label in range(4):
        learner.learn_chunk(*chunk(label, 12))
        learner.end_experience()
    assert learner.predict(X).shape == (8,)


def test_er_tells_the_model_which_classes_are_seen():
    calls = []

    class Recording(NearestMean):
        def learn(self, x, y, *, classes=None):
            calls.append(classes.tolist())
            super().learn(x, y)

    learner = ERLearner(lambda rng: Recording(), epochs=1)
    learner.learn_chunk(*chunk(2))
    learner.learn_chunk(*chunk(0))
    assert calls == [[2], [0, 2]]


class WrongShape(NearestMean):
    def logits(self, x):
        return super().logits(x)[:, :2]


class NotFinite(NearestMean):
    def logits(self, x):
        return np.full((len(x), 4), np.nan)


class Stateless(NearestMean):
    def set_state(self, state):
        pass


class Aliasing(NearestMean):
    def set_state(self, state):
        self.sums, self.counts = state["sums"], state["counts"]


class PartialState(NearestMean):
    def get_state(self):
        return {"sums": self.sums.copy()}

    def set_state(self, state):
        self.sums = state["sums"].copy()


@pytest.mark.parametrize(
    "broken, message",
    [
        (WrongShape, "shape"),
        (NotFinite, "NaN"),
        (Stateless, "restore"),
        (Aliasing, "aliases"),
        (PartialState, "set_state|get_state"),
    ],
)
def test_check_model_rejects_broken_models(broken, message):
    with pytest.raises(ValueError, match=message):
        check_model(lambda rng: broken(), X, Y)


def test_check_model_rejects_missing_members_and_hidden_randomness():
    with pytest.raises(ValueError, match="protocol"):
        check_model(lambda rng: object(), X, Y)
    unseeded = np.random.default_rng(0)
    with pytest.raises(ValueError, match="generator"):
        check_model(lambda rng: SoftmaxRegression(unseeded), X, Y)


@pytest.mark.parametrize("strategy", [SkillMemoryLearner, ERLearner])
def test_strategy_rejects_bad_model_output(strategy):
    learner = strategy(lambda rng: NotFinite())
    learner.learn_chunk(*chunk(0))
    with pytest.raises(ValueError, match="NaN"):
        learner.predict(X)

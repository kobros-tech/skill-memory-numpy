# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The strategies: rehearse-and-retrain, and an experience-replay (ER) baseline.

Both own their memory and learning policy, and reach models only through
``skill_memory.interface``. Inputs are raw samples everywhere: ``augment`` and
``preprocess`` turn them into model inputs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .interface import Model, ModelFactory, copy_state, scores
from .memory import SampleMemory, positive_int

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]
Preprocess = Callable[[np.ndarray], np.ndarray]


class _Rehearsal:
    """Input validation, preprocessing and prediction shared by the strategies."""

    num_classes: int
    sample_shape: tuple[int, ...] | None = None

    def __init__(self, augment: Augment | None, preprocess: Preprocess | None):
        if augment is not None and preprocess is None:
            raise ValueError(
                "augment needs preprocess, which predict applies instead of augment "
                "(pass preprocess=lambda x: x if none is needed)"
            )
        self._augment = augment
        self._preprocess = preprocess
        self.seen_classes: set[int] = set()
        self.samples_seen = 0

    def _train_inputs(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._augment is not None:
            return self._augment(x, rng)
        return x if self._preprocess is None else self._preprocess(x)

    def _check_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.ndim < 1:
            raise ValueError("x must have a leading sample dimension")
        if np.issubdtype(x.dtype, np.inexact) and not np.isfinite(x).all():
            raise ValueError("x contains NaN or infinity")
        if self.sample_shape is not None and x.shape[1:] != self.sample_shape:
            raise ValueError(
                f"samples have shape {x.shape[1:]}, expected {self.sample_shape}"
            )
        return x

    def _check_batch(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._check_x(x), np.asarray(y)
        if y.ndim != 1 or len(x) == 0 or len(x) != len(y):
            raise ValueError("x and y must be non-empty and of equal length")
        if (
            not np.issubdtype(y.dtype, np.integer)
            or y.min() < 0
            or y.max() >= self.num_classes
        ):
            raise ValueError(f"labels must be integers in [0, {self.num_classes})")
        return x, y

    def _classifier(self) -> Model:
        raise NotImplementedError

    def end_experience(self) -> None:
        """Neither strategy uses task boundaries."""

    def predict(self, x) -> np.ndarray:
        """Class ids for raw inputs, chosen among the classes seen so far."""
        if not self.seen_classes:
            raise RuntimeError("nothing learned yet")
        x = self._check_x(x)
        if not len(x):
            return np.empty(0, np.int64)
        model = self._classifier()
        inputs = x if self._preprocess is None else self._preprocess(x)
        seen = np.array(sorted(self.seen_classes))
        return seen[scores(model, inputs)[:, seen].argmax(1)]


class RetrainLearner(_Rehearsal):
    """Keep a rehearsal memory, and retrain a fresh classifier from it.

    Nothing is learned online: each prediction after new data comes from a model
    trained from scratch on the sample memory.

    Args:
        model_factory: ``rng -> Model``.
        retention, per_class, total: see ``SampleMemory``.
        epochs, batch_size: classifier training.
        augment: ``(x, rng) -> model inputs``, used for training.
        preprocess: ``x -> model inputs``, used for prediction. Required with
            ``augment``; used for training too when there is no ``augment``.
        warm_start: start each training from the previous classifier's state
            instead of a fresh one, usually with fewer ``epochs``. The result
            then depends on when earlier trainings happened.
    """

    def __init__(
        self,
        model_factory: ModelFactory,
        *,
        retention: str = "total",
        per_class: int = 20,
        total: int = 2000,
        epochs: int = 3,
        batch_size: int = 10,
        augment: Augment | None = None,
        preprocess: Preprocess | None = None,
        seed: int | None = 0,
        warm_start: bool = False,
    ):
        super().__init__(augment, preprocess)
        self.warm_start = bool(warm_start)
        self._trained: Model | None = None  # last classifier, for warm_start
        self.epochs = positive_int("epochs", epochs)
        self.batch_size = positive_int("batch_size", batch_size)
        self.model_factory = model_factory

        # The first stream is unused. Keeping three keeps 0.5.0's classifiers.
        _, fit, init = np.random.SeedSequence(seed).spawn(3)
        self._fit_seed = int(np.random.default_rng(fit).integers(2**63))
        self.memory = SampleMemory(retention, per_class, total, seed)
        self.model: Model | None = None
        self.num_classes = model_factory(np.random.default_rng(init)).num_classes

    # -- training -----------------------------------------------------------

    def learn_chunk(self, x, y) -> None:
        """Store one mini-batch of raw samples.

        All or nothing: if this raises, the learner is left as it was.
        """
        x, y = self._check_batch(x, y)
        classes = [int(c) for c in np.unique(y)]
        self.memory.check_room(set(classes))
        saved = self.memory.snapshot()
        try:
            for c in classes:
                self.memory.add(x[y == c], c)
        except BaseException:
            self.memory.restore(saved)
            raise
        self.sample_shape = x.shape[1:]
        self.samples_seen += len(y)
        self.seen_classes.update(classes)
        self.model = None

    # -- inference ----------------------------------------------------------

    def consolidate(self) -> RetrainLearner:
        """Train a classifier on the sample memory, if it has changed.

        By default the result depends only on the seed, the memory and
        ``samples_seen``, not on how often ``predict`` was called earlier. With
        ``warm_start`` it also depends on the earlier trainings.
        """
        if not self.seen_classes:
            raise RuntimeError("nothing learned yet")
        if self.model is not None:
            return self
        rng = np.random.default_rng([self._fit_seed, self.samples_seen])
        x, y = self.memory.arrays()
        model = self.model_factory(rng)
        if self.warm_start and self._trained is not None:
            # a new object, so a failed training leaves the previous one intact
            model.set_state(self._trained.get_state())
        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            for i in range(0, len(y), self.batch_size):
                pick = order[i : i + self.batch_size]
                model.learn(self._train_inputs(x[pick], rng), y[pick])
        self.model = model
        if self.warm_start:
            self._trained = model
        return self

    def _classifier(self) -> Model:
        self.consolidate()
        assert self.model is not None
        return self.model

    def stats(self) -> dict[str, int]:
        return {
            "samples_seen": self.samples_seen,
            "samples_retained": len(self.memory),
        }


class ERLearner(_Rehearsal):
    """Experience replay with a class-balanced buffer (baseline).

    Each chunk is learned together with ``batch_size`` replayed samples,
    ``epochs`` times. ``model`` receives the ids of the classes seen so far.
    """

    def __init__(
        self,
        model_factory: ModelFactory,
        *,
        total: int = 2000,
        epochs: int = 3,
        batch_size: int = 10,
        augment: Augment | None = None,
        preprocess: Preprocess | None = None,
        seed: int | None = 0,
    ):
        super().__init__(augment, preprocess)
        self.epochs = positive_int("epochs", epochs)
        self.batch_size = positive_int("batch_size", batch_size)
        replay, init = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(replay)
        self.model = model_factory(np.random.default_rng(init))
        self.num_classes = self.model.num_classes
        self.memory = SampleMemory("total", total=total, seed=seed)

    def learn_chunk(self, x, y) -> None:
        """Learn one mini-batch. If this raises, the learner is left as it was."""
        x, y = self._check_batch(x, y)
        classes = [int(c) for c in np.unique(y)]
        self.memory.check_room(set(classes))
        saved = (
            self.memory.snapshot(),
            self.rng.bit_generator.state,
            copy_state(self.model.get_state()),
        )
        try:
            seen = np.array(sorted(self.seen_classes.union(classes)))
            for _ in range(self.epochs):
                bx, by = self._train_inputs(x, self.rng), y
                if len(self.memory):
                    rx, ry = self.memory.draw(self.rng, self.batch_size)
                    bx = np.concatenate([bx, self._train_inputs(rx, self.rng)])
                    by = np.concatenate([by, ry])
                self.model.learn(bx, by, classes=seen)
            for c in classes:
                self.memory.add(x[y == c], c)  # raw, re-augmented at every replay
        except BaseException:
            memory, rng_state, state = saved
            self.memory.restore(memory)
            self.rng.bit_generator.state = rng_state
            self.model.set_state(state)
            raise
        self.sample_shape = x.shape[1:]
        self.samples_seen += len(y)
        self.seen_classes.update(classes)

    def consolidate(self) -> ERLearner:
        return self

    def _classifier(self) -> Model:
        return self.model

    def stats(self) -> dict[str, int]:
        return {
            "samples_seen": self.samples_seen,
            "samples_retained": len(self.memory),
        }

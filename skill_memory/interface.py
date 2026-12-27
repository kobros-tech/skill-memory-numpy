# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The contract between continual-learning strategies and predictive models.

Strategies use only what is declared here. A model needs no base class,
registration, hook or callback: implementing these members is enough.
See ``docs/model-interface.md`` for the full contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Model(Protocol):
    """A classifier over the class ids ``0 .. num_classes - 1``."""

    @property
    def num_classes(self) -> int:
        """Number of columns returned by ``logits``."""

    def learn(
        self, x: np.ndarray, y: np.ndarray, *, classes: np.ndarray | None = None
    ) -> object:
        """Update on one batch. The return value is ignored.

        ``classes``, if given, holds the ids of the classes currently in play.
        A model may use it to restrict its update, or ignore it.
        """

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Finite scores, shape ``(len(x), num_classes)``; softmax gives p(class).

        Must not change the model.
        """

    def get_state(self) -> Mapping[str, np.ndarray]:
        """Everything that ``learn`` changes, as named arrays."""

    def set_state(self, state: Mapping[str, np.ndarray]) -> None:
        """Restore a state returned by ``get_state``, without aliasing it."""


ModelFactory = Callable[[np.random.Generator], Model]
"""Returns a new, untrained model. All its randomness comes from the generator."""


@runtime_checkable
class Strategy(Protocol):
    """What ``run_protocol`` needs from a continual-learning strategy."""

    def learn_chunk(self, x: np.ndarray, y: np.ndarray) -> None: ...

    def end_experience(self) -> None: ...

    def consolidate(self) -> object: ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...

    def stats(self) -> dict[str, int]: ...


def scores(model: Model, x: np.ndarray) -> np.ndarray:
    """``model.logits(x)``, with its shape and values checked."""
    out = np.asarray(model.logits(x))
    if out.shape != (len(x), model.num_classes):
        raise ValueError(
            f"{type(model).__name__}.logits returned shape {out.shape}, "
            f"expected {(len(x), model.num_classes)}"
        )
    if not np.isfinite(out).all():
        raise ValueError(f"{type(model).__name__}.logits returned NaN or infinity")
    return out


def copy_state(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: np.array(value) for key, value in state.items()}


def check_model(factory: ModelFactory, x: np.ndarray, y: np.ndarray) -> None:
    """Raise ``ValueError`` if models built by ``factory`` break the contract.

    ``x`` and ``y`` are a small labelled batch in the form the model receives,
    that is, after any preprocessing. The check is a smoke test, not a proof.
    """

    def build() -> Model:
        return factory(np.random.default_rng(0))

    model = build()
    if not isinstance(model, Model):
        raise ValueError(f"{type(model).__name__} lacks a member of the Model protocol")
    if not isinstance(model.num_classes, (int, np.integer)) or model.num_classes < 1:
        raise ValueError("num_classes must be a positive integer")

    initial = copy_state(model.get_state())
    first = scores(model, x).copy()
    if not np.array_equal(first, scores(model, x)):
        raise ValueError("logits is not deterministic or changes the model")
    if not np.array_equal(first, scores(build(), x)):
        raise ValueError("factory does not take all its randomness from the generator")

    model.learn(x, y, classes=np.unique(y))
    learned = scores(model, x).copy()
    learned_state = copy_state(model.get_state())
    model.set_state(initial)
    if not np.array_equal(first, scores(model, x)):
        raise ValueError("set_state does not restore the initial state")
    model.set_state(learned_state)
    if not np.array_equal(learned, scores(model, x)):
        raise ValueError("get_state does not capture everything learn changes")

    given = copy_state(learned_state)
    other = build()
    other.set_state(given)
    other.learn(x, y)  # classes is optional
    for key, value in given.items():
        if not np.array_equal(value, learned_state[key]):
            raise ValueError("set_state aliases the arrays it was given")

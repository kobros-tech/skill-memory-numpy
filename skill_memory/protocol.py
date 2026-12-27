# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Online class-incremental evaluation and metrics."""

from __future__ import annotations

import time

import numpy as np

from .trace import Outcome, Trace


def average_forgetting(history):
    """Mean over all seen tasks of (best accuracy so far - current accuracy)."""
    final = history[-1]
    return float(
        np.mean(
            [
                max(h[t] for h in history if t < len(h)) - final[t]
                for t in range(len(final))
            ]
        )
    )


def run_protocol(
    learner,
    benchmark,
    *,
    seed=0,
    chunk_size=10,
    val_size=0.05,
    test_limit=None,
    log=print,
    on_experience=None,
    split="test",
):
    """Train online, evaluate on all seen tasks after each experience.

    split="val" scores on the held-out part of the training data, for tuning.
    Evaluation labels are read only here, to score predictions. The learner gets
    raw images: build it with ``augment=benchmark.augment`` and
    ``preprocess=benchmark.normalize``.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if test_limit is not None and test_limit < 1:
        raise ValueError("test_limit must be positive or None")
    experiences = benchmark.experiences(seed, val_size, split)
    x_eval, y_eval = (
        (benchmark.x_train, benchmark.y_train)
        if split == "val"
        else (benchmark.x_test, benchmark.y_test)
    )
    history, tests = [], []
    start = time.perf_counter()
    for t, (train, test) in enumerate(experiences):
        for i in range(0, len(train), chunk_size):
            idx = train[i : i + chunk_size]
            learner.learn_chunk(benchmark.x_train[idx], benchmark.y_train[idx])
        learner.end_experience()
        tests.append(test[:test_limit])
        learner.consolidate()
        trace = getattr(learner, "trace", None)
        outcome = Outcome(t + 1) if isinstance(trace, Trace) else None
        correct = []
        for i in tests:
            predictions, labels = learner.predict(x_eval[i]), y_eval[i]
            correct.append(predictions == labels)
            if outcome is not None:
                outcome.add(predictions, labels)
        if outcome is not None:
            trace.outcomes.append(outcome.result())
        history.append([float(c.mean()) for c in correct])
        accuracy = float(np.concatenate(correct).mean())
        if on_experience:  # called after every experience, so partial runs survive
            on_experience(
                experience=t + 1,
                n_experiences=len(experiences),
                accuracies=history[-1],
                n_test=[len(i) for i in tests],
                seconds=round(time.perf_counter() - start, 1),
                **learner.stats(),
            )
        log(
            f"experience {t + 1}/{len(experiences)}: accuracy={accuracy:.4f} "
            f"forgetting={average_forgetting(history):.4f} {learner.stats()}"
        )
    return {
        "final_accuracy": accuracy,
        "average_forgetting": average_forgetting(history),
        "history": history,
        **learner.stats(),
    }

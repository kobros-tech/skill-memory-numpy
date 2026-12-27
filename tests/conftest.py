# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Models written outside the package, and small data, shared by the tests."""

import numpy as np
import pytest

from skill_memory import MLP, Benchmark


class NearestMean:
    """No gradients, no layers, no learning rate."""

    def __init__(self, num_features=64, num_classes=4):
        self.num_classes = num_classes
        self.sums = np.zeros((num_classes, num_features))
        self.counts = np.zeros(num_classes)

    def learn(self, x, y, *, classes=None):
        np.add.at(self.sums, y, x.reshape(len(x), -1))
        np.add.at(self.counts, y, 1)

    def logits(self, x):
        means = self.sums / np.maximum(self.counts, 1)[:, None]
        distance = ((x.reshape(len(x), -1)[:, None] - means[None]) ** 2).mean(-1)
        return np.where(self.counts > 0, -distance, -1e12)

    def get_state(self):
        return {"sums": self.sums.copy(), "counts": self.counts.copy()}

    def set_state(self, state):
        self.sums, self.counts = state["sums"].copy(), state["counts"].copy()


class SoftmaxRegression:
    """A linear model with a random initialisation."""

    def __init__(self, rng, num_features=64, num_classes=4):
        self.num_classes = num_classes
        self.w = rng.normal(0, 0.01, (num_features, num_classes))

    def learn(self, x, y, *, classes=None):
        x = x.reshape(len(x), -1)
        z = x @ self.w
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(len(y)), y] -= 1
        self.w -= 0.1 * x.T @ p / len(y)

    def logits(self, x):
        return x.reshape(len(x), -1) @ self.w

    def get_state(self):
        return {"w": self.w.copy()}

    def set_state(self, state):
        self.w = state["w"].copy()


FACTORIES = {
    "mlp": lambda rng: MLP(64, 4, hidden=16, rng=rng),
    "nearest_mean": lambda rng: NearestMean(),
    "softmax": SoftmaxRegression,
}


@pytest.fixture(params=sorted(FACTORIES))
def factory(request):
    return FACTORIES[request.param]


def toy_benchmark(n=40, classes=4):
    rng = np.random.default_rng(0)
    proto = rng.integers(0, 256, (classes, 1, 8, 8))

    def make(count):
        y = np.repeat(np.arange(classes), count)
        x = proto[y] + rng.normal(0, 40, (len(y), 1, 8, 8))
        return np.clip(x, 0, 255).astype(np.uint8), y

    return Benchmark("toy", *make(n), *make(10), (0.0,), (1.0,), 2)


@pytest.fixture
def toy():
    return toy_benchmark()


def chunk(label, n=4, seed=0):
    rng = np.random.default_rng([seed, label])
    return rng.random((n, 64)) + label, np.full(n, label)

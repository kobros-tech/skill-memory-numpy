# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Plug in your own model: a nearest-class-mean classifier.

It has no gradients, layers or learning rate, and imports nothing from the
package's models. The strategy is the same one that drives the MLP.
"""

import numpy as np

from skill_memory import SkillMemoryLearner, check_model


class NearestMean:
    def __init__(self, num_features: int, num_classes: int):
        self.num_classes = num_classes
        self.sums = np.zeros((num_classes, num_features))
        self.counts = np.zeros(num_classes)

    def learn(self, x, y, *, classes=None):
        np.add.at(self.sums, y, x)
        np.add.at(self.counts, y, 1)

    def logits(self, x):
        means = self.sums / np.maximum(self.counts, 1)[:, None]
        distance = ((x[:, None, :] - means[None]) ** 2).sum(-1)
        # A large finite penalty for classes without data: logits must be finite.
        return np.where(self.counts > 0, -0.5 * distance, -1e12)

    def get_state(self):
        return {"sums": self.sums.copy(), "counts": self.counts.copy()}

    def set_state(self, state):
        self.sums = state["sums"].copy()
        self.counts = state["counts"].copy()


def factory(rng):
    return NearestMean(num_features=16, num_classes=4)


rng = np.random.default_rng(0)
centers = rng.normal(0, 3, (4, 16))
y = np.repeat([0, 1, 2, 3], 100)
x = centers[y] + rng.normal(size=(len(y), 16))

check_model(factory, x[::50], y[::50])  # fail early if the contract is broken

learner = SkillMemoryLearner(factory, total=40, epochs=1, seed=0)
for start in range(0, len(y), 10):
    learner.learn_chunk(x[start : start + 10], y[start : start + 10])
    if (start + 10) % 200 == 0:
        learner.end_experience()

accuracy = (learner.predict(x) == y).mean()
print(f"accuracy: {accuracy:.3f}", learner.stats())
assert accuracy > 0.9

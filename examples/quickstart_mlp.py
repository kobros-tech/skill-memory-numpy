# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Skill Memory with the bundled MLP on a small synthetic stream."""

import numpy as np

from skill_memory import MLP, SkillMemoryLearner

rng = np.random.default_rng(0)
centers = rng.normal(0, 3, (4, 16))


def sample(classes, per_class):
    y = np.repeat(classes, per_class)
    return centers[y] + rng.normal(size=(len(y), 16)), y


learner = SkillMemoryLearner(
    lambda rng: MLP(16, num_classes=4, lr=0.05, rng=rng), total=80, seed=0
)

for task in ([0, 1], [2, 3]):
    x, y = sample(task, 100)
    order = rng.permutation(len(y))
    for start in range(0, len(y), 10):
        pick = order[start : start + 10]
        learner.learn_chunk(x[pick], y[pick])
    learner.end_experience()

x_test, y_test = sample([0, 1, 2, 3], 50)
accuracy = (learner.predict(x_test) == y_test).mean()
print(f"accuracy: {accuracy:.3f}", learner.stats())
assert accuracy > 0.9

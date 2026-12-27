# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Time the parts of a small Skill Memory run and fingerprint its results.

    PYTHONPATH=. python scripts/measure_skills.py --model mlp
    PYTHONPATH=. python scripts/measure_skills.py --model resnet

``mlp`` uses split_digits; ``resnet`` uses random CIFAR-shaped images, so its
timings are meaningful and its accuracies are not. To compare two versions of
the package, point PYTHONPATH at each: the fingerprints must match.
"""

import argparse
import hashlib
import time
from collections import defaultdict

import numpy as np

from skill_memory import MLP, Benchmark, SkillMemoryLearner, SlimResNet18, run_protocol
from skill_memory.data import load


def synthetic(classes=20, train=20, test=10):
    rng = np.random.default_rng(0)
    proto = rng.integers(0, 256, (classes, 3, 32, 32))

    def make(n):
        y = np.repeat(np.arange(classes), n)
        x = proto[y] + rng.normal(0, 60, (len(y), 3, 32, 32))
        return np.clip(x, 0, 255).astype(np.uint8), y

    return Benchmark(
        "synthetic", *make(train), *make(test), (0.5,) * 3, (0.25,) * 3, 5, 4, True
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "resnet"], default="mlp")
    p.add_argument("--no-skills", action="store_true")
    a = p.parse_args()
    bm = load("split_digits") if a.model == "mlp" else synthetic()

    def factory(rng):
        if a.model == "mlp":
            return MLP(64, bm.num_classes, rng=rng)
        return SlimResNet18(bm.num_classes, lr=0.06, rng=rng)

    learner = SkillMemoryLearner(
        factory,
        augment=bm.augment,
        preprocess=bm.normalize,
        total=200,
        use_skills=not a.no_skills,
    )
    seconds, stack = defaultdict(float), []

    def timed(obj, attr, label):
        """Exclusive time: a nested part is not counted twice."""
        function = getattr(obj, attr)

        def wrapper(*args, **kwargs):
            stack.append(0.0)
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                total = time.perf_counter() - start
                seconds[label] += total - stack.pop()
                if stack:
                    stack[-1] += total

        setattr(obj, attr, wrapper)

    timed(learner, "_probe", "decision: probing skills")
    timed(learner, "_train_skill", "skill training")
    for obj, attr in [
        (learner.skills, "add"),
        (learner.skills, "get"),
        (learner.skills, "update"),
        (learner._worker, "get_state"),
        (learner._worker, "set_state"),
    ]:
        timed(obj, attr, "skill state copies")
    timed(learner, "consolidate", "classifier consolidation")
    timed(learner, "predict", "evaluation")
    result = run_protocol(learner, bm, log=lambda _: None)

    for label, value in seconds.items():
        print(f"{label:28s}{value:8.2f} s")
    print(f"{'accuracy':28s}{result['final_accuracy']:8.4f}")
    digest = hashlib.sha256(repr((learner.decisions, result["history"])).encode())
    for state in [*learner.skills.states, learner.model.get_state()]:
        for key in sorted(state):
            digest.update(state[key].tobytes())
    print(f"{'fingerprint':28s}{digest.hexdigest()[:16]}")


if __name__ == "__main__":
    main()

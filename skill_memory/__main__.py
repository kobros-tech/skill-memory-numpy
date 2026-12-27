# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Command line: python -m skill_memory --benchmark split_digits"""

import argparse
import os
from pathlib import Path

import numpy as np

from . import (
    MLP,
    ERLearner,
    SkillMemoryLearner,
    SlimResNet18,
    __version__,
    artifacts,
    run_protocol,
)
from .data import load
from .report import FIELDS, read, summarize, write
from .trace import Trace


def _run(a, bm, factory, label, seed, out):
    """Train and evaluate one seed, rewriting its CSV after every experience."""
    common = {
        "augment": bm.augment,
        "preprocess": bm.normalize,
        "seed": seed,
        "total": a.memory,
        "epochs": a.epochs,
    }
    if a.method == "er":
        learner = ERLearner(factory, **common)
    else:
        learner = SkillMemoryLearner(
            factory,
            retention=a.retention,
            per_class=a.per_class,
            use_skills=not a.no_skills,
            score_floor=a.score_floor,
            **common,
        )
    learner.trace = Trace()
    print(f"== {label} on {a.benchmark}, seed {seed}, lr {a.lr}, epochs {a.epochs}")
    path = out / f"run_{a.benchmark}_{label}_seed{seed}.csv"
    trace_path = out / f"trace_{a.benchmark}_{label}_seed{seed}.json"
    rows = []
    skilled = a.method != "er" and not a.no_skills
    model = learner.model if a.method == "er" else learner._worker
    settings = {"total": a.memory, "epochs": a.epochs}
    if a.method == "er":
        settings["batch_size"] = learner.batch_size
    else:
        settings.update(
            retention=a.retention,
            per_class=a.per_class,
            use_skills=not a.no_skills,
            score_floor=a.score_floor,
            batch_size=learner.batch_size,
            skill_epochs=learner.skill_epochs,
            max_skills=learner.skills.max_skills,
            probe_size=learner.probe_size,
            max_safety_candidates=learner.max_candidates,
            forgetting_margin=learner.margin,
            reuse_is_mutable=learner.mutable,
        )
    configuration = {
        "learner": settings,
        "method": a.method,
        "lr": a.lr,
        "seed": seed,
        "model": artifacts.model_description(model),
        "data": {
            "benchmark": a.benchmark,
            "split": a.split,
            "train_shape": list(bm.x_train.shape),
            "test_shape": None if a.split == "val" else list(bm.x_test.shape),
            "n_experiences": bm.n_experiences,
            "val_size": 0.05,
            "chunk_size": 10,
            "class_order": [
                sorted({int(c) for c in bm.y_train[train]})
                for train, _ in bm.experiences(seed, 0.05, a.split)
            ],
        },
    }
    environment = artifacts.environment()

    def record(
        experience,
        n_experiences,
        accuracies,
        n_test,
        seconds,
        samples_seen,
        samples_retained,
        **_,
    ):
        for task, (accuracy, count) in enumerate(zip(accuracies, n_test)):
            values = [a.benchmark, label, seed, experience, n_experiences, task]
            values += [accuracy, count, samples_seen, samples_retained, seconds]
            values += [os.environ.get("GITHUB_SHA", __version__), np.__version__]
            values += [a.lr, a.epochs, a.split]
            rows.append(dict(zip(FIELDS, values)))
        write(path, rows, FIELDS)
        artifacts.save(
            trace_path,
            artifacts.payload(
                (a.benchmark, label, seed),
                learner.trace,
                learner.skills if skilled else None,
                configuration,
                environment,
            ),
        )

    run_protocol(
        learner,
        bm,
        seed=seed,
        val_size=0.05,
        chunk_size=10,
        on_experience=record,
        split=a.split,
    )
    return path


def main(argv=None):
    p = argparse.ArgumentParser(prog="skill_memory")
    p.add_argument("--benchmark", default="split_digits")
    p.add_argument("--method", choices=["skill_memory", "er"], default="skill_memory")
    p.add_argument(
        "--retention",
        choices=["total", "per_class", "per_chunk"],
        default="total",
        help="per_chunk is unbounded",
    )
    p.add_argument("--per-class", type=int, default=20)
    p.add_argument("--memory", type=int, default=2000, help="size for ER / total")
    p.add_argument("--no-skills", action="store_true")
    p.add_argument(
        "--score-floor",
        type=float,
        default=0.9,
        help="minimum new-class score for reuse; 1 disables cross-class reuse",
    )
    p.add_argument("--lr", type=float, default=0.1, help="SGD learning rate")
    p.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="classifier epochs, or ER updates per mini-batch",
    )
    p.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="use val for tuning, test only for the final comparison",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--data", default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    bm = load(a.benchmark, a.data, a.download)
    _, channels, size, _ = bm.x_train.shape

    def factory(rng):
        if a.benchmark == "split_digits":
            return MLP(channels * size * size, bm.num_classes, lr=a.lr, rng=rng)
        return SlimResNet18(bm.num_classes, channels, size, lr=a.lr, rng=rng)

    if a.method == "er":
        label = f"er-{a.memory}"
    else:
        budget = a.memory if a.retention == "total" else a.per_class
        label = f"skill_memory-{a.retention}-{budget}"
        if a.no_skills:
            label += "-noskills"
        elif a.score_floor != p.get_default("score_floor"):
            label += f"-floor{a.score_floor:g}"
    # changed settings and validation runs get their own name, so they never mix
    if a.lr != p.get_default("lr"):
        label += f"-lr{a.lr:g}"
    if a.epochs != p.get_default("epochs"):
        label += f"-epochs{a.epochs}"
    if a.split == "val":
        label += "-val"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = [_run(a, bm, factory, label, seed, out) for seed in a.seeds]
    for row in summarize(read(paths)):
        print(row)


if __name__ == "__main__":
    main()

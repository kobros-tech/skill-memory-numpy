"""python -m skill_memory --benchmark split_cifar100 --method skill_memory"""

import argparse
import os
from pathlib import Path

import numpy as np

from . import MLP, ERLearner, SkillMemoryLearner, SlimResNet18, __version__, run_protocol
from .data import load
from .report import FIELDS, read, summarize, write


def main(argv=None):
    p = argparse.ArgumentParser(prog="skill_memory")
    p.add_argument("--benchmark", default="split_digits")
    p.add_argument("--method", choices=["skill_memory", "er"], default="skill_memory")
    p.add_argument("--retention", choices=["total", "per_class"], default="total")
    p.add_argument("--per-class", type=int, default=20)
    p.add_argument("--memory", type=int, default=2000, help="size for ER / total")
    p.add_argument("--no-skills", action="store_true")
    p.add_argument("--lr", type=float, help="Skill Memory classifier learning rate")
    p.add_argument("--epochs", type=int, help="Skill Memory classifier epochs (default 3)")
    p.add_argument("--er-lr", type=float,
                   help="ER learning rate (default: ocl_survey's tuned value on "
                        "split_cifar100, else 0.1)")
    p.add_argument("--er-passes", type=int, help="ER updates per mini-batch (default 3)")
    p.add_argument("--split", choices=["test", "val"], default="test",
                   help="use val for tuning, test only for the final comparison")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--data", default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    bm = load(a.benchmark, a.data, a.download)
    _, channels, size, _ = bm.x_train.shape

    def factory(rng):
        if a.benchmark == "split_digits":
            return MLP(channels * size * size, bm.num_classes, rng=rng)
        return SlimResNet18(bm.num_classes, channels, size, rng=rng)

    tuned = 0.0598728574654861  # ocl_survey best_configs/split_cifar100/er.yaml
    if a.method == "er":
        label = f"er-{a.memory}"
        given = {"lr": a.er_lr, "passes": a.er_passes}
        lr = a.er_lr if a.er_lr is not None else (
            tuned if a.benchmark == "split_cifar100" else 0.1)
        epochs = a.er_passes if a.er_passes is not None else 3
    else:
        budget = a.memory if a.retention == "total" else a.per_class
        label = f"skill_memory-{a.retention}-{budget}"
        if a.no_skills:
            label += "-noskills"
        given = {"lr": a.lr, "epochs": a.epochs}
        lr = a.lr if a.lr is not None else tuned
        epochs = a.epochs if a.epochs is not None else 3
    # overridden settings and validation runs get their own name, so never mix
    label += "".join(f"-{k}{v:g}" for k, v in given.items() if v is not None)
    if a.split == "val":
        label += "-val"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = []
    for seed in a.seeds:
        common = {"augment": bm.augment, "seed": seed, "total": a.memory,
                  "lr": lr, "epochs": epochs}
        if a.method == "er":
            learner = ERLearner(factory, **common)
        else:
            learner = SkillMemoryLearner(factory, retention=a.retention,
                                         per_class=a.per_class,
                                         use_skills=not a.no_skills, **common)
        print(f"== {label} on {a.benchmark}, seed {seed}, lr {lr}, epochs {epochs}")
        path = out / f"run_{a.benchmark}_{label}_seed{seed}.csv"
        rows = []

        def record(experience, n_experiences, accuracies, n_test, seconds,
                   samples_seen, samples_retained, **_):
            for task, (accuracy, count) in enumerate(zip(accuracies, n_test)):
                rows.append(dict(zip(FIELDS, [
                    a.benchmark, label, seed, experience, n_experiences, task,
                    accuracy, count, samples_seen, samples_retained, seconds,
                    os.environ.get("GITHUB_SHA", __version__), np.__version__,
                    lr, epochs, a.split])))
            write(path, rows, FIELDS)

        run_protocol(learner, bm, seed=seed, on_experience=record, split=a.split)
        paths.append(path)
    for row in summarize(read(paths)):
        print(row)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Public names, evaluation, report, command line and examples."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from conftest import FACTORIES, toy_benchmark

import skill_memory
import skill_memory.__main__ as cli
from skill_memory import (
    SkillMemoryLearner,
    average_forgetting,
    report,
    run_protocol,
)


def test_public_names():
    for name in skill_memory.__all__:
        assert getattr(skill_memory, name) is not None


def test_no_framework_imports():
    root = Path(skill_memory.__file__).parent
    for path in root.glob("*.py"):
        text = path.read_text()
        assert "import torch" not in text and "avalanche" not in text.lower()


def test_forgetting_definition():
    assert average_forgetting([[0.9]]) == 0.0
    history = [[0.6], [0.8, 0.7], [0.5, 0.7, 0.9]]
    assert average_forgetting(history) == pytest.approx(0.1)


def test_test_data_cannot_influence_training():
    def state(bm):
        learner = SkillMemoryLearner(
            FACTORIES["softmax"], augment=bm.augment, preprocess=bm.normalize
        )
        run_protocol(learner, bm, log=lambda _: None)
        return learner.model.w

    bm = toy_benchmark()
    first = state(bm)
    bm.x_test = 255 - bm.x_test
    np.testing.assert_array_equal(first, state(bm))


@pytest.mark.parametrize("kwargs", [{"chunk_size": 0}, {"test_limit": 0}])
def test_protocol_rejects_bad_settings(toy, kwargs):
    with pytest.raises(ValueError):
        run_protocol(SkillMemoryLearner(FACTORIES["mlp"]), toy, **kwargs)


def test_validation_split_never_reads_test_data(tmp_path, monkeypatch):
    bm = toy_benchmark()
    bm.x_test = bm.y_test = None
    monkeypatch.setattr(cli, "load", lambda *_: bm)
    cli.main(
        ["--method", "er", "--memory", "40", "--split", "val", "--lr", "0.05"]
        + ["--out", str(tmp_path)]
    )
    row = report.read(tmp_path.glob("run_*.csv"))[0]
    assert (row["method"], row["split"], row["lr"]) == (
        "er-40-lr0.05-val",
        "val",
        "0.05",
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--method", "er"],
        ["--retention", "total"],
        ["--retention", "per_chunk"],
        ["--retention", "per_class", "--no-skills"],
    ],
)
def test_command_line(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(cli, "load", lambda *_: toy_benchmark())
    cli.main([*flags, "--memory", "40", "--out", str(tmp_path)])
    rows = report.read(tmp_path.glob("run_*.csv"))
    assert report.summarize(rows)[0]["complete_runs"] == 1


def test_configurations_get_separate_labels(tmp_path, monkeypatch):
    """Runs with different settings must never be averaged together."""
    monkeypatch.setattr(cli, "load", lambda *_: toy_benchmark())
    per_chunk = ["--retention", "per_chunk", "--no-skills"]
    for flags in (
        ["--method", "er"],
        ["--method", "er", "--lr", "0.03"],
        ["--method", "er", "--epochs", "1"],
        ["--retention", "total"],
        per_chunk,
        [*per_chunk, "--lr", "0.0598728574654861"],
        [*per_chunk, "--split", "val"],
    ):
        cli.main([*flags, "--memory", "40", "--out", str(tmp_path)])
    paths = list(tmp_path.glob("run_*.csv"))
    assert len(paths) == len(report.summarize(report.read(paths))) == 7


def test_report_separates_incomplete_runs(tmp_path):
    def rows(seed, last):
        return [
            dict(
                zip(
                    report.FIELDS,
                    ["toy", "er", seed, e, 2, t, 0.5 + 0.25 * (e == t + 1)]
                    + [10, 100, 40, 1.0, "x", "y", 0.1, 3, "test"],
                )
            )
            for e in range(1, last + 1)
            for t in range(e)
        ]

    report.write(tmp_path / "run_a.csv", rows(0, 2), report.FIELDS)
    report.write(tmp_path / "run_b.csv", rows(1, 1), report.FIELDS)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        report.main([str(tmp_path), "--out", str(out), "--expect-runs", "2"])
    row = report.read([out / "summary.csv"])[0]
    assert (row["complete_runs"], row["incomplete_runs"]) == ("1", "1")
    assert float(row["accuracy"]) == 0.625 and float(row["forgetting"]) == 0.125


@pytest.mark.parametrize("name", ["quickstart_mlp", "custom_model"])
def test_examples_run(name):
    runpy.run_path(str(Path(__file__).parents[1] / "examples" / f"{name}.py"))


@pytest.mark.parametrize(
    "missing",
    [
        [(3, 0)],  # first task of the last experience
        [(3, 1)],  # a middle task
        [(3, 2)],  # the newest task
        [(2, 0), (2, 1)],  # a whole earlier experience
        [(1, 0)],  # nothing usable is left
    ],
)
def test_report_rejects_runs_with_missing_rows(missing):
    def rows(seed, skip):
        return [
            dict(
                zip(
                    report.FIELDS,
                    ["toy", "er", seed, e, 3, t, 0.5, 10, 100, 40, 1.0],
                )
            )
            for e in (1, 2, 3)
            for t in range(e)
            if (e, t) not in skip
        ]

    (row,) = report.summarize(rows(0, []) + rows(1, missing))
    assert (row["complete_runs"], row["incomplete_runs"]) == (1, 1)

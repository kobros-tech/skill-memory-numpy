# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Tracing records what happened and changes nothing."""

import hashlib
import json
import weakref
from pathlib import Path

import numpy as np
import pytest
from conftest import FACTORIES, NearestMean, chunk, toy_benchmark
from test_decisions import SharedFit, assert_same, run

import skill_memory.__main__ as cli
from skill_memory import (
    ERLearner,
    SkillMemoryLearner,
    artifacts,
    report,
    run_protocol,
)
from skill_memory.memory import SkillMemory
from skill_memory.trace import OPERATIONS, Outcome, Trace


def traced(**settings):
    learner = SkillMemoryLearner(lambda rng: NearestMean(), **settings)
    learner.trace = Trace()
    return learner


def finished_skill(monkeypatch, scores, **settings):
    """Learn class 0, finish the task, then learn class 1 with fixed scores."""
    learner = traced(**settings)
    learner.learn_chunk(*chunk(0))
    learner.end_experience()
    monkeypatch.setattr(learner, "_score", lambda x, c: scores[c])
    learner.learn_chunk(*chunk(1))
    return learner


def test_scratch_and_continuation():
    learner = traced()
    learner.learn_chunk(*chunk(0))
    learner.learn_chunk(*chunk(0, seed=1))
    (only,) = learner.trace.decisions
    assert (only["decision"], only["rejection_reason"]) == ("scratch", "no_skills")
    assert only["candidates"] == [] and learner.trace.continuations == 1
    learner.learn_chunk(*chunk(1))
    assert learner.trace.decisions[-1]["rejection_reason"] == "no_eligible_skills"


def test_cross_class_reuse(monkeypatch):
    learner = finished_skill(monkeypatch, {0: (1.0, 1.0), 1: (0.99, 1.0)})
    d = learner.trace.decisions[-1]
    assert (d["task"], d["decision"], d["selected_skill"]) == (1, "reuse", 0)
    (c,) = d["candidates"]
    assert c["status"] == "selected" and c["safety_evaluated"] and c["passed_safety"]
    assert c["old_accuracy"] == 1.0 and d["rejection_reason"] == ""


@pytest.mark.parametrize(
    "scores, reason, evaluated",
    [
        (
            {0: (1.0, 1.0), 1: (0.5, 1.0)},
            "no_candidate_passed_new_class_test",
            False,
        ),
        ({0: (0.0, 0.0), 1: (0.99, 1.0)}, "failed_old_class_safety", True),
    ],
)
def test_rejection_reasons(monkeypatch, scores, reason, evaluated):
    d = finished_skill(monkeypatch, scores).trace.decisions[-1]
    assert d["rejection_reason"] == reason
    assert d["candidates"][0]["safety_evaluated"] is evaluated
    assert (d["candidates"][0]["old_accuracy"] is None) is not evaluated


def test_ranking_and_candidate_limit_reasons():
    def record(max_candidates, scored, checked):
        trace = Trace()
        trace.decision(
            2,
            "scratch",
            2,
            n_skills=2,
            classes_seen=3,
            skills_after=3,
            skill_bytes_after=0,
            eligible={1},
            scored=scored,
            checked=checked,
            max_candidates=max_candidates,
            score_floor=0.9,
            margin=0.05,
        )
        return trace.decisions[0]["rejection_reason"]

    scored = [
        {"skill": s, "new_score": 0.95, "new_accuracy": 1.0, "chance": 0.0}
        for s in (0, 1)
    ]
    assert record(1, scored, []) == "candidate_limit"
    checked = [{**scored[1], "old_accuracy": 1.0}]
    assert record(5, scored, checked) == "rejected_by_ranking"


def test_counters(monkeypatch):
    learner = finished_skill(monkeypatch, {0: (1.0, 1.0), 1: (0.99, 1.0)})
    learner.predict(chunk(0)[0])
    calls = {op: learner.trace.computation[op] for op in OPERATIONS}
    assert calls["skill_subsystem"]["calls"] == 2
    assert calls["skill_probe"]["calls"] == 2
    assert (
        calls["new_class_scoring"]["calls"],
        calls["new_class_scoring"]["samples"],
    ) == (1, 4)
    assert (
        calls["old_class_safety"]["calls"],
        calls["old_class_safety"]["samples"],
    ) == (1, 4)
    assert calls["skill_training"]["samples"] == 8
    assert calls["skill_state_store"]["calls"] == 2
    assert calls["classifier_consolidation"]["samples"] == 8
    assert calls["classifier_evaluation"]["calls"] == 1
    assert calls["online_training"]["calls"] == 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("floor", [0.9, None])
@pytest.mark.parametrize("name", [*sorted(FACTORIES), "shared_fit"])
def test_tracing_changes_nothing(name, floor):
    factory = FACTORIES.get(name, lambda rng: SharedFit())

    class Traced(SkillMemoryLearner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.trace = Trace()

    a, b = (run(c, factory, score_floor=floor) for c in (Traced, SkillMemoryLearner))
    assert_same(a, b)
    assert a.memory.rng.bit_generator.state == b.memory.rng.bit_generator.state
    test = np.concatenate([chunk(c, seed=9)[0] for c in range(4)])
    np.testing.assert_array_equal(a.predict(test), b.predict(test))
    for key, value in a.model.get_state().items():
        np.testing.assert_array_equal(value, b.model.get_state()[key])


def test_er_is_unchanged_by_tracing():
    a, b = (ERLearner(FACTORIES["mlp"]) for _ in range(2))
    a.trace = Trace()
    for c in range(4):
        a.learn_chunk(*chunk(c))
        b.learn_chunk(*chunk(c))
    for key, value in a.model.get_state().items():
        np.testing.assert_array_equal(value, b.model.get_state()[key])
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    assert a.trace.computation["online_training"]["calls"] == 4


def test_rollback_drops_decisions():
    learner = traced(max_skills=1)
    learner.learn_chunk(*chunk(0))
    x, y = (np.concatenate(p) for p in zip(chunk(0), chunk(1)))
    with pytest.raises(RuntimeError):
        learner.learn_chunk(x, y)
    assert len(learner.trace.decisions) == 1 and learner.trace.continuations == 0


def test_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load", lambda *_: toy_benchmark())
    for flags in (["--method", "er"], [], ["--score-floor", "1"]):
        cli.main([*flags, "--memory", "40", "--out", str(tmp_path)])
    out = tmp_path / "out"
    report.main([str(tmp_path), "--out", str(out)])
    documented = (Path(__file__).parents[1] / "docs" / "artifacts.md").read_text()
    for name, columns in artifacts.COLUMNS.items():
        assert (out / name).read_text().splitlines()[0] == ",".join(columns)
        assert all(f"`{column}`" in documented for column in columns), name
    config = json.loads((out / "configuration.json").read_text())
    environment = json.loads((out / "environment.json").read_text())
    assert len(config) == len(environment) == 3
    assert environment[0]["environment"]["numpy"] == np.__version__
    summary = (out / "summary.md").read_text()
    assert "predictions identical" in summary and "no skill subsystem" in summary
    rows = report.read([out / "skill_contribution.csv"])
    assert {r["value"] for r in rows if r["metric"] == "skill_subsystem"} == {
        "disabled"
    }
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    report.main([str(tmp_path), "--out", str(out)])
    assert first == {p.name: p.read_bytes() for p in out.iterdir()}


def test_missing_traces_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load", lambda *_: toy_benchmark())
    cli.main(["--method", "er", "--memory", "40", "--out", str(tmp_path)])
    next(tmp_path.glob("trace_*.json")).unlink()
    report.main([str(tmp_path), "--out", str(tmp_path / "out")])
    summary = (tmp_path / "out" / "summary.md").read_text()
    assert (
        "1 run(s) have no trace file" in summary and "nothing was measured" in summary
    )
    trace = tmp_path / "out" / "decision_trace.csv"
    assert len(trace.read_text().splitlines()) == 1


def test_an_empty_trace_exports():
    data = artifacts.payload(
        ("toy", "m", 0), Trace(), SkillMemory(), {"learner": {"score_floor": 0.9}}, {}
    )
    tables = artifacts.tables([data], [])
    assert tables["decision_trace.csv"] == []
    assert tables["prediction_comparison.csv"] == []
    assert "| toy | m | 1 | 0 | 0 |" in artifacts.findings([data], 0)


def test_skill_storage_growth():
    learner = traced()
    per_skill = sum(v.nbytes for v in learner._initial_state.values())
    for c in (0, 1, 0, 2):
        learner.learn_chunk(*chunk(c))
    growth = [
        (d["classes_seen"], d["skills_after"], d["skill_bytes_after"])
        for d in learner.trace.decisions
    ]
    assert growth == [(n, n, n * per_skill) for n in (1, 2, 3)]
    assert learner.skills.nbytes() == 3 * per_skill
    config = {"learner": {"score_floor": 0.9}}
    data = artifacts.payload(("toy", "m", 0), learner.trace, learner.skills, config, {})
    rows = artifacts.tables([data], [])["skill_contribution.csv"]
    values = {(r["metric"], r["id"]): r["value"] for r in rows}
    assert values["skill_storage_bytes", ""] == 3 * per_skill
    assert values["skill_storage_bytes_per_skill", ""] == per_skill
    assert values["skill_bytes_by_classes_seen", 2] == 2 * per_skill


def test_incremental_outcome_equals_all_at_once():
    p = np.array([0, 1, 1, 2, 2, 0, 1])
    y = np.array([0, 1, 0, 2, 1, 0, 1])
    outcome = Outcome(1)
    for part in (slice(0, 3), slice(3, 4), slice(4, None)):
        outcome.add(p[part], y[part])
    result = outcome.result()
    # the bytes the earlier all-at-once implementation hashed
    expected = hashlib.sha256(p.astype("<i8").tobytes()).hexdigest()
    assert result["predictions_sha256"] == expected
    strided = Outcome(1)  # non-contiguous and narrower integers hash the same
    strided.add(np.repeat(p, 2)[::2].astype(np.int32), y)
    assert strided.result()["predictions_sha256"] == expected
    assert result["classes"] == [
        {"class_id": int(c), "accuracy": float((p[y == c] == c).mean()), "n": n}
        for c, n in ((0, 3), (1, 3), (2, 1))
    ]


def test_evaluation_keeps_no_earlier_predictions():
    learner = traced()
    predict, earlier = learner.predict, []

    def watched(x):
        assert all(ref() is None for ref in earlier[:-1])
        out = predict(x)
        earlier.append(weakref.ref(out))
        return out

    learner.predict = watched
    run_protocol(learner, toy_benchmark(), log=lambda _: None)
    assert len(earlier) == 3 and len(learner.trace.outcomes) == 2


def pairing_run(method, floor, seed=0, lr=0.1, digest="a"):
    return {
        "benchmark": "toy",
        "method": method,
        "seed": seed,
        "configuration": {"lr": lr, "learner": {"score_floor": floor}},
        "environment": {"git_commit": "c"},
        "skill_classes": [[0]],
        "decisions": [],
        "continuations": 0,
        "outcomes": [{"predictions_sha256": digest}],
    }


def test_comparison_pairs_only_the_intended_runs():
    base = [pairing_run("scratch", 1.0), pairing_run("reuse", 0.9)]
    others = [
        pairing_run("floor0.5", 0.5, digest="b"),
        pairing_run("other-lr", 0.9, lr=0.2, digest="b"),
        pairing_run("other-seed", 0.9, seed=1, digest="b"),
    ]
    for traces in (base + others, others + base):
        (line,) = artifacts._same_predictions(traces)
        assert "predictions identical" in line
    (line,) = artifacts._same_predictions([*base, pairing_run("again", 0.9)])
    assert "ambiguous" in line and "again" in line
    (line,) = artifacts._same_predictions([base[0], others[0]])
    assert "Not available" in line

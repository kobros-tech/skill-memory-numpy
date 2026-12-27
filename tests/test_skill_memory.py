import pickle

import numpy as np
import pytest

import skill_memory.__main__ as cli
import skill_memory.nn as nn
from skill_memory import (
    MLP,
    ERLearner,
    SkillMemoryLearner,
    SlimResNet18,
    report,
    run_protocol,
)
from skill_memory.protocol import average_forgetting
from skill_memory.data import Benchmark, load
from skill_memory.decision import find_best_skill
from skill_memory.memory import SampleMemory


def toy(n=40, classes=4):
    rng = np.random.default_rng(0)
    proto = rng.integers(0, 256, (classes, 1, 8, 8))

    def make(count):
        y = np.repeat(np.arange(classes), count)
        x = proto[y] + rng.normal(0, 40, (len(y), 1, 8, 8))
        return np.clip(x, 0, 255).astype(np.uint8), y

    return Benchmark("toy", *make(n), *make(10), (0.0,), (1.0,), 2)


def factory(rng):
    return MLP(64, 4, hidden=16, rng=rng)


def run(bm, **kwargs):
    learner = SkillMemoryLearner(factory, augment=bm.augment, seed=1, **kwargs)
    result = run_protocol(learner, bm, seed=1, log=lambda _: None)
    return learner, result


def test_gradients_match_finite_differences(monkeypatch):
    monkeypatch.setattr(nn, "DTYPE", np.float64)
    rng = np.random.default_rng(0)
    model = SlimResNet18(3, 1, 32, nf=2, rng=rng)
    x, y = rng.normal(size=(3, 1, 32, 32)), np.array([0, 1, 2])

    def loss():
        return nn.cross_entropy(model.forward(x, True), y)[0]

    model.backward(nn.cross_entropy(model.forward(x, True), y)[1])
    for _, layer in model.modules():
        for key, grad in layer.grads.items():
            value = layer.params[key]
            index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
            old, eps = value[index], 1e-6
            value[index] = old + eps
            up = loss()
            value[index] = old - eps
            down = loss()
            value[index] = old
            assert grad[index] == pytest.approx((up - down) / (2 * eps), rel=1e-3, abs=1e-7)


def test_bounded_retention_respects_budget():
    per_class = SampleMemory("per_class", per_class=5)
    total = SampleMemory("total", total=12)
    for c in range(4):
        for _ in range(20):
            per_class.add(np.zeros((10, 2)), c)
            total.add(np.zeros((10, 2)), c)
    assert len(per_class) == 20 and len(total) == 12


def test_default_is_the_original_retention():
    bm = toy()
    with pytest.warns(UserWarning, match="not comparable"):
        learner, result = run(bm)
    assert result["samples_retained"] == result["samples_seen"]


def test_bounded_memory_is_raw():
    bm = toy()
    learner, result = run(bm, retention="total", total=40)
    assert result["samples_retained"] == 40 < result["samples_seen"]
    assert learner.memory.arrays()[0].dtype == np.uint8  # augmented at use, not storage


def test_forgetting_matches_notebook_definition():
    assert average_forgetting([[0.9]]) == 0.0
    # task 0: best 0.8, now 0.5. task 1: best 0.7, now 0.7. task 2: newest.
    assert average_forgetting([[0.6], [0.8, 0.7], [0.5, 0.7, 0.9]]) == pytest.approx(0.1)


def test_validation_split_never_reads_test_data(tmp_path, monkeypatch):
    bm = toy()
    for train, val in bm.experiences(0, 0.1, "val"):
        assert len(val) == 8 and not set(val) & set(train)
    bm.x_test = bm.y_test = None
    monkeypatch.setattr(cli, "load", lambda *_: bm)
    cli.main(["--method", "er", "--memory", "40", "--split", "val", "--er-lr", "0.05",
              "--out", str(tmp_path)])
    row = report.read(tmp_path.glob("run_*.csv"))[0]
    assert (row["method"], row["split"], row["lr"]) == ("er-40-lr0.05-val", "val", "0.05")


@pytest.mark.filterwarnings("ignore:retention")
@pytest.mark.parametrize("retention", ["per_chunk", "per_class"])
def test_skills_do_not_affect_predictions(retention):
    bm = toy()
    with_skills, a = run(bm, retention=retention, per_class=5)
    without, b = run(bm, retention=retention, per_class=5, use_skills=False)
    assert a["skills"] > 0 and b["skills"] == 0
    assert a["history"] == b["history"]
    for key, value in with_skills.model.state().items():
        np.testing.assert_array_equal(value, without.model.state()[key])


def test_test_data_cannot_influence_training():
    bm = toy()
    a, _ = run(bm, retention="per_class", per_class=5)
    bm.x_test = np.random.default_rng(5).integers(0, 256, bm.x_test.shape).astype(np.uint8)
    b, _ = run(bm, retention="per_class", per_class=5)
    for key, value in a.model.state().items():
        np.testing.assert_array_equal(value, b.model.state()[key])


def test_split_is_disjoint_and_holds_out_validation():
    bm = toy()
    split = bm.experiences(seed=0, val_size=0.1)
    train = np.concatenate([tr for tr, _ in split])
    assert len(train) == len(set(train.tolist())) == 4 * 36
    classes = [set(bm.y_train[tr]) for tr, _ in split]
    assert not classes[0] & classes[1]


def test_decision_requires_old_class_safety():
    good = {"skill": 0, "chance": 0.0, "old_accuracy": 1.0, "new_score": 0.99, "new_accuracy": 1.0}
    assert find_best_skill([good])["skill"] == 0
    assert find_best_skill([{**good, "old_accuracy": 0.01}]) is None
    assert find_best_skill([]) is None


def test_er_learns_and_stays_in_budget():
    bm = toy()
    learner = ERLearner(factory, total=40, augment=bm.augment)
    result = run_protocol(learner, bm, log=lambda _: None)
    assert result["samples_retained"] == 40 and result["final_accuracy"] > 0.8


def test_save_load_and_label_validation(tmp_path):
    model = factory(np.random.default_rng(0))
    model.save(tmp_path / "m.npz")
    other = factory(np.random.default_rng(1))
    other.load(tmp_path / "m.npz")
    x = np.ones((2, 1, 8, 8), np.float32)
    np.testing.assert_array_equal(model.logits(x), other.logits(x))
    with pytest.raises(ValueError):
        SkillMemoryLearner(factory).learn_chunk(x, np.array([0, 9]))


def test_cifar100_loader_reads_the_official_layout(tmp_path):
    folder = tmp_path / "cifar-100-python"
    folder.mkdir()
    for split in ("train", "test"):
        batch = {b"data": np.zeros((200, 3072), np.uint8), b"fine_labels": list(range(100)) * 2}
        (folder / split).write_bytes(pickle.dumps(batch))
    bm = load("split_cifar100", tmp_path)
    assert bm.x_train.shape == (200, 3, 32, 32) and len(bm.experiences(0)) == 20
    assert bm.augment(bm.x_train[:4], np.random.default_rng(0)).dtype == np.float32


def test_report_separates_incomplete_runs(tmp_path):
    def rows(seed, last):
        return [dict(zip(report.FIELDS, ["toy", "er", seed, e, 2, t, 0.5 + 0.25 * (e == t + 1),
                                         10, 100, 40, 1.0, "x", "y", 0.1, 3, "test"]))
                for e in range(1, last + 1) for t in range(e)]

    report.write(tmp_path / "run_a.csv", rows(0, 2), report.FIELDS)
    report.write(tmp_path / "run_b.csv", rows(1, 1), report.FIELDS)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        report.main([str(tmp_path), "--out", str(out), "--expect-runs", "2"])
    row = report.read([out / "summary.csv"])[0]
    assert (row["complete_runs"], row["incomplete_runs"]) == ("1", "1")
    assert float(row["accuracy"]) == 0.625 and float(row["forgetting"]) == 0.125


@pytest.mark.parametrize("flags", [["--method", "er"], ["--retention", "total"], ["--retention", "per_chunk"],
                                   ["--retention", "per_class"]])
def test_command_line(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(cli, "load", lambda *_: toy())
    cli.main([*flags, "--memory", "40", "--out", str(tmp_path)])
    rows = report.read(tmp_path.glob("run_*.csv"))
    assert report.summarize(rows)[0]["complete_runs"] == 1


def test_er_matches_avalanche_masking_and_drop_last():
    bm = toy()
    learner = ERLearner(factory, total=40, augment=bm.augment)
    before = learner.model.state()
    learner.learn_chunk(bm.x_train[:4], bm.y_train[:4])  # short chunk: no update
    for key, value in learner.model.state().items():
        np.testing.assert_array_equal(value, before[key])
    learner.learn_chunk(bm.x_train[:10], bm.y_train[:10])  # only class 0 seen
    np.testing.assert_array_equal(learner.model.state()["1.w"][1:], before["1.w"][1:])
    assert set(learner.predict(bm.normalize(bm.x_test))) == {0}


def _learner_with_skills(count, **kwargs):
    learner = SkillMemoryLearner(factory, **kwargs)
    x = np.ones((4, 1, 8, 8), np.float32)
    for c in range(count):
        learner.skills.add(learner.initial_state, c)
        learner.memory.items[c] = list(x)
        learner.completed_classes.add(c)
    return learner, x


@pytest.mark.parametrize("cap, checked", [(5, 5), (None, 7), (2, 2)])
def test_safety_candidate_limit(cap, checked):
    learner = SkillMemoryLearner(lambda rng: MLP(64, 8, rng=rng), max_safety_candidates=cap)
    x = np.ones((4, 1, 8, 8), np.float32)
    for c in range(7):
        learner.skills.add(learner.initial_state, c)
        learner.memory.items[c] = list(x)
        learner.completed_classes.add(c)
    assert len(learner._probe(7, x)) == checked


@pytest.mark.parametrize("mutable", [True, False])
def test_reuse_mutability(monkeypatch, mutable):
    learner, x = _learner_with_skills(1, reuse_is_mutable=mutable)
    before = learner.skills.states[0]["1.w"].copy()
    learner.learn_chunk(x, np.zeros(4, int))  # class 0 is known: REUSE
    assert learner.decisions == [(0, "reuse", 0)]
    assert np.array_equal(before, learner.skills.states[0]["1.w"]) is not mutable


def test_scratch_starts_from_the_initial_state():
    learner = SkillMemoryLearner(factory, skill_lr=0.0)
    x = np.ones((4, 1, 8, 8), np.float32)
    learner.learn_chunk(x, np.zeros(4, int))
    learner.learn_chunk(x, np.ones(4, int))
    assert [d[1] for d in learner.decisions] == ["scratch", "scratch"]
    for skill in learner.skills.states:
        for key, value in skill.items():
            np.testing.assert_array_equal(value, learner.initial_state[key])

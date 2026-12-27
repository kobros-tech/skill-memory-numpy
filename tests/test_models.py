# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

import skill_memory.nn as nn
from skill_memory import MLP, SlimResNet18, check_model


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
            assert grad[index] == pytest.approx(
                (up - down) / (2 * eps), rel=1e-3, abs=1e-7
            )


def test_resnet_satisfies_the_contract():
    x = np.random.default_rng(0).random((4, 3, 32, 32)).astype(np.float32)
    check_model(
        lambda rng: SlimResNet18(3, nf=2, lr=0.05, rng=rng), x, np.array([0, 1, 2, 0])
    )


def test_classes_argument_freezes_other_outputs():
    model = MLP(4, 3, rng=np.random.default_rng(0))
    before = model.get_state()["1.w"]
    model.learn(np.ones((2, 4)), np.array([0, 0]), classes=np.array([0, 1]))
    after = model.get_state()["1.w"]
    np.testing.assert_array_equal(before[2], after[2])
    assert not np.array_equal(before[:2], after[:2])


def test_save_load(tmp_path):
    model, other = (MLP(64, 4, rng=np.random.default_rng(i)) for i in (0, 1))
    model.save(tmp_path / "m.npz")
    other.load(tmp_path / "m.npz")
    x = np.ones((2, 64))
    np.testing.assert_array_equal(model.logits(x), other.logits(x))


@pytest.mark.parametrize("other", [MLP(64, 5), MLP(64, 4, hidden=8)])
def test_mismatched_state_changes_nothing(other):
    model = MLP(64, 4, rng=np.random.default_rng(0))
    before = model.get_state()
    with pytest.raises(ValueError):
        model.set_state(other.get_state())
    with pytest.raises(ValueError, match="keys"):
        model.set_state({})
    for key, value in model.get_state().items():
        np.testing.assert_array_equal(value, before[key])


@pytest.mark.parametrize("lr", [-1, np.nan, np.inf])
def test_invalid_learning_rate(lr):
    with pytest.raises(ValueError):
        MLP(4, 2, lr=lr)

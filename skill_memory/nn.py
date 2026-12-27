# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Minimal NumPy layers and the two bundled models.

Strategies never import this module; they use ``skill_memory.interface``.

Images are (N, C, H, W) at the public interface and NHWC internally.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DTYPE = np.float32


def _uniform(rng, shape, fan_in):
    bound = 1.0 / np.sqrt(fan_in)
    return rng.uniform(-bound, bound, shape).astype(DTYPE)


class Layer:
    def __init__(self):
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}
        self.buffers: dict[str, np.ndarray] = {}
        self.children: list[Layer] = []

    def modules(self, prefix=""):
        yield prefix, self
        for i, child in enumerate(self.children):
            yield from child.modules(f"{prefix}{i}.")


class Linear(Layer):
    def __init__(self, n_in, n_out, rng):
        super().__init__()
        self.params = {
            "w": _uniform(rng, (n_out, n_in), n_in),
            "b": _uniform(rng, (n_out,), n_in),
        }

    def forward(self, x, train):
        self.x = x if train else None
        return x @ self.params["w"].T + self.params["b"]

    def backward(self, dy):
        self.grads = {"w": dy.T @ self.x, "b": dy.sum(0)}
        return dy @ self.params["w"]


class Conv2d(Layer):
    """Square convolution without bias. Weights are (out, in, k, k)."""

    def __init__(self, c_in, c_out, k, stride, rng):
        super().__init__()
        self.k, self.stride, self.pad = k, stride, k // 2
        self.params = {"w": _uniform(rng, (c_out, c_in, k, k), c_in * k * k)}

    def forward(self, x, train):
        p, k, s = self.pad, self.k, self.stride
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0))) if p else x
        win = sliding_window_view(xp, (k, k), axis=(1, 2))[:, ::s, ::s]
        n, h, w = win.shape[:3]
        cols = win.reshape(n * h * w, -1)
        weight = self.params["w"].reshape(len(self.params["w"]), -1)
        if train:
            self.cache = cols, xp.shape, (n, h, w)
        return (cols @ weight.T).reshape(n, h, w, -1)

    def backward(self, dy):
        cols, padded_shape, (n, h, w) = self.cache
        k, s, p = self.k, self.stride, self.pad
        weight = self.params["w"]
        dyf = dy.reshape(n * h * w, -1)
        self.grads = {"w": (dyf.T @ cols).reshape(weight.shape)}
        dcols = (dyf @ weight.reshape(len(weight), -1)).reshape(n, h, w, -1, k, k)
        dx = np.zeros(padded_shape, DTYPE)
        for i in range(k):
            for j in range(k):
                dx[:, i : i + s * h : s, j : j + s * w : s] += dcols[..., i, j]
        self.cache = None
        return dx[:, p : dx.shape[1] - p, p : dx.shape[2] - p]


class BatchNorm(Layer):
    momentum, eps = 0.1, 1e-5

    def __init__(self, c):
        super().__init__()
        self.params = {"g": np.ones(c, DTYPE), "b": np.zeros(c, DTYPE)}
        self.buffers = {"mean": np.zeros(c, DTYPE), "var": np.ones(c, DTYPE)}

    def forward(self, x, train):
        if train:
            # float64 accumulation: float32 sums over leading axes drift badly.
            mean = x.mean((0, 1, 2), dtype=np.float64).astype(x.dtype)
            var = np.square(x - mean).mean((0, 1, 2), dtype=np.float64).astype(x.dtype)
            count = x.size // x.shape[-1]
            m = self.momentum
            self.buffers["mean"] = (1 - m) * self.buffers["mean"] + m * mean
            unbiased = var * (count / max(count - 1, 1))
            self.buffers["var"] = (1 - m) * self.buffers["var"] + m * unbiased
        else:
            mean, var = self.buffers["mean"], self.buffers["var"]
        std = np.sqrt(var + self.eps)
        xhat = (x - mean) / std
        if train:
            self.cache = xhat, std
        return xhat * self.params["g"] + self.params["b"]

    def backward(self, dy):
        xhat, std = self.cache

        def total(a):
            return a.sum((0, 1, 2), dtype=np.float64).astype(a.dtype)

        self.grads = {"g": total(dy * xhat), "b": total(dy)}
        d = dy * self.params["g"]
        count = dy.size // dy.shape[-1]
        self.cache = None
        return (d - total(d) / count - xhat * (total(d * xhat) / count)) / std


class BasicBlock(Layer):
    def __init__(self, c_in, c_out, stride, rng):
        super().__init__()
        self.children = [
            Conv2d(c_in, c_out, 3, stride, rng),
            BatchNorm(c_out),
            Conv2d(c_out, c_out, 3, 1, rng),
            BatchNorm(c_out),
        ]
        self.has_projection = stride != 1 or c_in != c_out
        if self.has_projection:
            self.children += [Conv2d(c_in, c_out, 1, stride, rng), BatchNorm(c_out)]

    def forward(self, x, train):
        c = self.children
        h = c[1].forward(c[0].forward(x, train), train)
        self.m1 = h > 0
        h = c[3].forward(c[2].forward(h * self.m1, train), train)
        h = h + (
            c[5].forward(c[4].forward(x, train), train) if self.has_projection else x
        )
        self.m2 = h > 0
        return h * self.m2

    def backward(self, dy):
        c = self.children
        dy = dy * self.m2
        d = c[2].backward(c[3].backward(dy)) * self.m1
        d = c[0].backward(c[1].backward(d))
        return d + (c[4].backward(c[5].backward(dy)) if self.has_projection else dy)


class SGDModel(Layer):
    """A NumPy network that implements ``skill_memory.Model`` with plain SGD."""

    num_classes: int

    def __init__(self, lr):
        super().__init__()
        if not (np.isfinite(lr) and lr >= 0):
            raise ValueError("lr must be a finite non-negative number")
        self.lr = lr

    def get_state(self):
        return {
            name + key: value.copy()
            for name, mod in self.modules()
            for store in (mod.params, mod.buffers)
            for key, value in store.items()
        }

    def set_state(self, state):
        slots = [
            (store, key, name + key)
            for name, mod in self.modules()
            for store in (mod.params, mod.buffers)
            for key in store
        ]
        if {full for _, _, full in slots} != set(state):
            raise ValueError("state keys do not match this model")
        for store, key, full in slots:  # check everything before changing anything
            if state[full].shape != store[key].shape:
                raise ValueError(f"shape mismatch for {full}")
        for store, key, full in slots:
            store[key] = np.array(state[full], DTYPE)

    def save(self, path):
        np.savez(path, **self.get_state())

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.set_state({key: data[key] for key in data.files})

    def learn(self, x, y, *, classes=None):
        """One SGD step. Outputs outside ``classes`` receive no gradient."""
        logits = self.forward(x, train=True)
        if classes is None:
            loss, dlogits = cross_entropy(logits, y)
        else:
            active = np.zeros(self.num_classes, bool)
            active[classes] = True
            loss, dlogits = cross_entropy(np.where(active, logits, -1000.0), y)
            dlogits = dlogits * active
        self.backward(dlogits)
        for _, mod in self.modules():
            for key, grad in mod.grads.items():
                mod.params[key] -= self.lr * grad
        return loss

    def logits(self, x, batch_size=128):
        return np.concatenate(
            [
                self.forward(x[i : i + batch_size], train=False)
                for i in range(0, len(x), batch_size)
            ]
        )


class MLP(SGDModel):
    """One hidden ReLU layer. Inputs of any shape with ``n_in`` values each."""

    def __init__(self, n_in, num_classes, hidden=64, *, lr=0.1, rng=None):
        super().__init__(lr)
        rng = rng or np.random.default_rng()
        self.num_classes = num_classes
        self.children = [Linear(n_in, hidden, rng), Linear(hidden, num_classes, rng)]

    def forward(self, x, train):
        h = self.children[0].forward(x.reshape(len(x), -1).astype(DTYPE), train)
        self.mask = h > 0
        return self.children[1].forward(h * self.mask, train)

    def backward(self, dy):
        return self.children[0].backward(self.children[1].backward(dy) * self.mask)


class SlimResNet18(SGDModel):
    """The slim ResNet-18 from the GEM paper. Inputs 32, 64 or 84 px."""

    def __init__(
        self, num_classes, in_channels=3, image_size=32, nf=20, *, lr=0.1, rng=None
    ):
        super().__init__(lr)
        if image_size not in (32, 64, 84):
            raise ValueError("image_size must be 32, 64 or 84")
        rng = rng or np.random.default_rng()
        self.num_classes = num_classes
        blocks, c = [], nf
        for i, width in enumerate((nf, 2 * nf, 4 * nf, 8 * nf)):
            blocks += [
                BasicBlock(c, width, 1 if i == 0 else 2, rng),
                BasicBlock(width, width, 1, rng),
            ]
            c = width
        features = 8 * nf * (1 if image_size == 32 else 4)
        self.children = [
            Conv2d(in_channels, nf, 3, 1, rng),
            BatchNorm(nf),
            *blocks,
            Linear(features, num_classes, rng),
        ]

    def forward(self, x, train):
        h = np.ascontiguousarray(x.transpose(0, 2, 3, 1), DTYPE)
        h = self.children[1].forward(self.children[0].forward(h, train), train)
        self.mask = h > 0
        h = h * self.mask
        for block in self.children[2:-1]:
            h = block.forward(h, train)
        n, height, width, c = h.shape
        ph, pw = height // 4, width // 4
        self.pool_shape = h.shape
        h = h[:, : ph * 4, : pw * 4].reshape(n, ph, 4, pw, 4, c).mean((2, 4))
        self.flat_shape = h.shape
        return self.children[-1].forward(h.transpose(0, 3, 1, 2).reshape(n, -1), train)

    def backward(self, dy):
        n, ph, pw, c = self.flat_shape
        d = self.children[-1].backward(dy).reshape(n, c, ph, pw).transpose(0, 2, 3, 1)
        full = np.zeros(self.pool_shape, DTYPE)
        full[:, : ph * 4, : pw * 4] = np.repeat(np.repeat(d, 4, 1), 4, 2) / 16
        for block in reversed(self.children[2:-1]):
            full = block.backward(full)
        full = full * self.mask
        return self.children[0].backward(self.children[1].backward(full))


def cross_entropy(logits, y):
    """Mean cross-entropy and its gradient with respect to the logits."""
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    rows = np.arange(len(y))
    grad = np.exp(logp)
    grad[rows, y] -= 1
    return float(-logp[rows, y].mean()), (grad / len(y)).astype(DTYPE)

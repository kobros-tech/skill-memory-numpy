# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Class-incremental split benchmarks, loaded with NumPy.

Raw images stay uint8 (N, C, H, W). `Benchmark.augment` / `Benchmark.normalize`
turn them into model inputs.
"""

from __future__ import annotations

import gzip
import hashlib
import pickle
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/"
CIFAR = {
    "cifar10": (
        "cifar-10-python.tar.gz",
        "c58f30108f718f92721af3b95e74349a",
        "cifar-10-batches-py",
    ),
    "cifar100": (
        "cifar-100-python.tar.gz",
        "eb9058c3a382ffc7106e4002c42a8d85",
        "cifar-100-python",
    ),
}


@dataclass
class Benchmark:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    mean: tuple
    std: tuple
    n_experiences: int
    crop_pad: int = 0
    flip: bool = False

    def __post_init__(self):
        for split in ("train", "test"):
            x, y = getattr(self, f"x_{split}"), getattr(self, f"y_{split}")
            if x.ndim != 4 or not len(x):
                raise ValueError(f"x_{split} must be a non-empty (N, C, H, W) array")
            if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer):
                raise ValueError(f"y_{split} must hold one integer label per image")
            if y.min() < 0:
                raise ValueError(f"y_{split} has negative labels")
        if self.x_train.shape[1:] != self.x_test.shape[1:]:
            raise ValueError("train and test images have different shapes")
        channels = self.x_train.shape[1]
        if len(self.mean) != channels or len(self.std) != channels:
            raise ValueError("mean and std need one value per channel")
        if min(self.std) <= 0:
            raise ValueError("std must be positive")
        if not np.array_equal(np.unique(self.y_train), np.arange(self.num_classes)):
            raise ValueError("training labels must cover 0 .. num_classes - 1")
        if self.y_test.max() >= self.num_classes:
            raise ValueError("test labels include classes absent from training")
        if self.n_experiences < 1 or self.num_classes % self.n_experiences:
            raise ValueError("classes must divide evenly into experiences")

    @property
    def num_classes(self):
        return int(self.y_train.max()) + 1

    def normalize(self, x):
        shape = (1, -1, 1, 1)
        mean = np.array(self.mean, np.float32).reshape(shape)
        std = np.array(self.std, np.float32).reshape(shape)
        return (x.astype(np.float32) / 255.0 - mean) / std

    def augment(self, x, rng):
        """Random crop with zero padding and horizontal flip, then normalise."""
        out = x
        if self.crop_pad:
            p, (n, _, h, w) = self.crop_pad, x.shape
            padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
            out = np.empty_like(x)
            for i, (top, left) in enumerate(rng.integers(0, 2 * p + 1, (n, 2))):
                out[i] = padded[i, :, top : top + h, left : left + w]
        if self.flip:
            flip = rng.random(len(out)) < 0.5
            out = np.where(flip[:, None, None, None], out[..., ::-1], out)
        return self.normalize(out)

    def experiences(self, seed, val_size=0.05, split="test"):
        """Class-incremental split: list of (train_indices, eval_indices).

        `val_size` of each class is held out and never used for training.
        eval_indices point into x_test (split="test") or into the held-out part
        of x_train (split="val").
        """
        if split not in ("test", "val"):
            raise ValueError(f"unknown split {split!r}")
        if not 0 <= val_size < 1:
            raise ValueError("val_size must be in [0, 1)")
        rng = np.random.default_rng(seed)
        order = rng.permutation(self.num_classes)
        result = []
        for classes in order.reshape(self.n_experiences, -1):
            train, val = [], []
            for c in classes:
                idx = rng.permutation(np.flatnonzero(self.y_train == c))
                held = int(round(val_size * len(idx)))
                train.append(idx[held:])
                val.append(idx[:held])
            if split == "val":
                evaluation = np.sort(np.concatenate(val))
                if not len(evaluation):
                    raise ValueError("val_size holds out no samples")
            else:
                evaluation = np.flatnonzero(np.isin(self.y_test, classes))
            result.append((rng.permutation(np.concatenate(train)), evaluation))
        return result


def _md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract(archive, target):
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(target, filter="data")
            return
        # Python < 3.10.12: allow only plain files and directories inside target.
        root = Path(target).resolve()
        for member in tar.getmembers():
            path = (root / member.name).resolve()
            if not (member.isfile() or member.isdir()) or not path.is_relative_to(root):
                raise RuntimeError(f"unsafe entry in archive: {member.name}")
        tar.extractall(target)


def _cifar_files(root, name, download):
    archive, md5, folder_name = CIFAR[name]
    folder = root / folder_name
    if folder.is_dir():
        return folder
    path = root / archive
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{folder} not found (pass download=True)")
        root.mkdir(parents=True, exist_ok=True)
        # Download beside the target so an interrupted run leaves no partial archive.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            partial = Path(tmp) / archive
            urllib.request.urlretrieve(CIFAR_URL + archive, partial)
            partial.replace(path)
    if _md5(path) != md5:
        raise RuntimeError(f"checksum mismatch for {path}: delete it and retry")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        _extract(path, tmp)
        shutil.move(Path(tmp) / folder_name, folder)
    return folder


class _ArrayUnpickler(pickle.Unpickler):
    """Loads dicts, lists and NumPy arrays only: batch files cannot run code."""

    ALLOWED = {
        ("_codecs", "encode"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.numeric", "_frombuffer"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def _cifar_batch(path, key, num_classes):
    if not path.is_file():
        raise FileNotFoundError(f"missing CIFAR batch file {path}")
    with open(path, "rb") as handle:
        batch = _ArrayUnpickler(handle, encoding="bytes").load()
    if not isinstance(batch, dict) or b"data" not in batch or key not in batch:
        raise ValueError(f"{path} is not a CIFAR batch with {key!r}")
    x, y = np.asarray(batch[b"data"]), np.asarray(batch[key])
    if x.dtype != np.uint8 or x.ndim != 2 or x.shape[1] != 3072:
        raise ValueError(f"{path}: data must be a uint8 (N, 3072) array")
    if (
        y.shape != (len(x),)
        or not np.issubdtype(y.dtype, np.integer)
        or (len(y) and (y.min() < 0 or y.max() >= num_classes))
    ):
        raise ValueError(f"{path}: need one label in [0, {num_classes}) per image")
    return x.reshape(-1, 3, 32, 32), y.astype(np.int64)


def _cifar(root, name, download):
    folder = _cifar_files(root, name, download)
    if name == "cifar100":
        splits, key, n = (["train"], ["test"]), b"fine_labels", 100
    else:
        train = [f"data_batch_{i}" for i in range(1, 6)]
        splits, key, n = (train, ["test_batch"]), b"labels", 10
    arrays = []
    for files in splits:
        xs, ys = zip(*(_cifar_batch(folder / f, key, n) for f in files))
        arrays += [np.concatenate(xs), np.concatenate(ys)]
    return arrays


def _idx(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        data = handle.read()
    dims = [int.from_bytes(data[4 + 4 * i : 8 + 4 * i], "big") for i in range(data[3])]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * data[3]).reshape(dims)


def _resize32(x):
    pos = np.clip((np.arange(32) + 0.5) * x.shape[-1] / 32 - 0.5, 0, x.shape[-1] - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, x.shape[-1] - 1)
    t = (pos - lo).astype(np.float32)
    rows = x[:, lo] * (1 - t)[:, None] + x[:, hi] * t[:, None]
    out = rows[:, :, lo] * (1 - t) + rows[:, :, hi] * t
    return out[:, None]  # left as unrounded floats


def _mnist(root):
    out = []
    for split in ("train", "t10k"):
        for kind in ("images-idx3-ubyte", "labels-idx1-ubyte"):
            found = sorted(root.rglob(f"{split}-{kind}*"))
            if not found:
                raise FileNotFoundError(
                    f"MNIST file {split}-{kind} not found under {root}"
                )
            array = _idx(found[0])
            out.append(_resize32(array) if array.ndim == 3 else array.astype(np.int64))
    return out


def _tinyimagenet(root):
    from PIL import Image  # optional dependency: pip install skill-memory[images]

    base = root / "tiny-imagenet-200"
    wnids = sorted((base / "wnids.txt").read_text().split())

    def load(paths):
        return np.stack(
            [np.asarray(Image.open(p).convert("RGB")) for p in paths]
        ).transpose(0, 3, 1, 2)

    train = [
        (p, i)
        for i, w in enumerate(wnids)
        for p in sorted((base / "train" / w / "images").glob("*.JPEG"))
    ]
    rows = (base / "val" / "val_annotations.txt").read_text().splitlines()
    test = [
        (base / "val" / "images" / r.split("\t")[0], wnids.index(r.split("\t")[1]))
        for r in rows
    ]
    return [
        load([p for p, _ in train]),
        np.array([i for _, i in train]),
        load([p for p, _ in test]),
        np.array([i for _, i in test]),
    ]


def _digits():
    from sklearn.datasets import load_digits  # optional: skill-memory[digits]

    d = load_digits()
    x = np.round(d.images * 255 / 16).astype(np.uint8)[:, None]
    order = np.random.RandomState(0).permutation(len(x))
    tr, te = order[:1400], order[1400:]
    return [x[tr], d.target[tr], x[te], d.target[te]]


def load(name, root="data", download=False, n_experiences=None):
    """Load a benchmark.

    name: split_cifar10, split_cifar100, split_mnist, split_tinyimagenet or
    split_digits. ``download`` applies to the CIFAR benchmarks only.
    """
    root = Path(root)
    imagenet_like = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    if name == "split_cifar100":
        spec = (
            _cifar(root, "cifar100", download),
            (0.5071, 0.4865, 0.4409),
            (0.2673, 0.2564, 0.2762),
            20,
            4,
            True,
        )
    elif name == "split_cifar10":
        spec = (_cifar(root, "cifar10", download), *imagenet_like, 5, 4, True)
    elif name == "split_mnist":
        spec = (_mnist(root), (0.0,), (1.0,), 5, 0, False)
    elif name == "split_tinyimagenet":
        spec = (_tinyimagenet(root), *imagenet_like, 20, 8, True)
    elif name == "split_digits":
        spec = (_digits(), (0.0,), (1.0,), 5, 0, False)
    else:
        raise ValueError(f"unknown benchmark {name!r}")
    arrays, mean, std, n, pad, flip = spec
    return Benchmark(
        name,
        *arrays,
        mean,
        std,
        n if n_experiences is None else n_experiences,
        pad,
        flip,
    )

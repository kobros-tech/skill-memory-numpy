"""The ocl_survey split benchmarks, loaded with NumPy.

Raw images stay uint8 (N, C, H, W). `Benchmark.augment` / `Benchmark.normalize`
turn them into model inputs.
"""

from __future__ import annotations

import gzip
import hashlib
import pickle
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CIFAR = {
    "cifar10": ("cifar-10-python.tar.gz", "c58f30108f718f92721af3b95e74349a",
                "cifar-10-batches-py"),
    "cifar100": ("cifar-100-python.tar.gz", "eb9058c3a382ffc7106e4002c42a8d85",
                 "cifar-100-python"),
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
                out[i] = padded[i, :, top:top + h, left:left + w]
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
        rng = np.random.default_rng(seed)
        order = rng.permutation(self.num_classes)
        if self.num_classes % self.n_experiences:
            raise ValueError("classes must divide evenly into experiences")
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
        urllib.request.urlretrieve(f"https://www.cs.toronto.edu/~kriz/{archive}", path)
    if hashlib.md5(path.read_bytes()).hexdigest() != md5:
        raise RuntimeError(f"checksum mismatch for {path}")
    with tarfile.open(path) as tar:
        tar.extractall(root, filter="data")
    return folder


def _cifar(root, name, download):
    folder = _cifar_files(root, name, download)
    if name == "cifar100":
        splits, key = (["train"], ["test"]), b"fine_labels"
    else:
        splits, key = ([f"data_batch_{i}" for i in range(1, 6)], ["test_batch"]), b"labels"
    arrays = []
    for files in splits:
        xs, ys = [], []
        for file in files:
            with open(folder / file, "rb") as handle:  # trusted dataset files only
                batch = pickle.load(handle, encoding="bytes")
            xs.append(batch[b"data"].reshape(-1, 3, 32, 32))
            ys += batch[key]
        arrays += [np.concatenate(xs), np.array(ys)]
    return arrays


def _idx(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        data = handle.read()
    dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(data[3])]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * data[3]).reshape(dims)


def _resize32(x):
    pos = np.clip((np.arange(32) + 0.5) * x.shape[-1] / 32 - 0.5, 0, x.shape[-1] - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, x.shape[-1] - 1)
    t = (pos - lo).astype(np.float32)
    rows = x[:, lo] * (1 - t)[:, None] + x[:, hi] * t[:, None]
    out = rows[:, :, lo] * (1 - t) + rows[:, :, hi] * t
    return out[:, None]  # unrounded floats, as torchvision resizes tensors


def _mnist(root):
    out = []
    for split in ("train", "t10k"):
        for kind in ("images-idx3-ubyte", "labels-idx1-ubyte"):
            found = sorted(root.rglob(f"{split}-{kind}*"))
            if not found:
                raise FileNotFoundError(f"MNIST file {split}-{kind} not found under {root}")
            array = _idx(found[0])
            out.append(_resize32(array) if array.ndim == 3 else array.astype(np.int64))
    return out


def _tinyimagenet(root):
    from PIL import Image  # optional dependency: pip install skill-memory[images]

    base = root / "tiny-imagenet-200"
    wnids = sorted((base / "wnids.txt").read_text().split())

    def load(paths):
        return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths]
                        ).transpose(0, 3, 1, 2)

    train = [(p, i) for i, w in enumerate(wnids)
             for p in sorted((base / "train" / w / "images").glob("*.JPEG"))]
    rows = (base / "val" / "val_annotations.txt").read_text().splitlines()
    test = [(base / "val" / "images" / r.split("\t")[0], wnids.index(r.split("\t")[1]))
            for r in rows]
    return [load([p for p, _ in train]), np.array([i for _, i in train]),
            load([p for p, _ in test]), np.array([i for _, i in test])]


def _digits():
    from sklearn.datasets import load_digits  # optional: skill-memory[digits]

    d = load_digits()
    x = np.round(d.images * 255 / 16).astype(np.uint8)[:, None]
    order = np.random.RandomState(0).permutation(len(x))
    tr, te = order[:1400], order[1400:]
    return [x[tr], d.target[tr], x[te], d.target[te]]


def load(name, root="data", download=False, n_experiences=None):
    """name: split_cifar100, split_cifar10, split_mnist, split_tinyimagenet, split_digits."""
    root = Path(root)
    imagenet_like = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    if name == "split_cifar100":
        spec = (_cifar(root, "cifar100", download),
                (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 20, 4, True)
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
    return Benchmark(name, *arrays, mean, std, n_experiences or n, pad, flip)

# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Datasets. CIFAR-10 is tested on small files in the official layout."""

import hashlib
import io
import os
import pickle
import tarfile
import urllib.request

import numpy as np
import pytest

from skill_memory import Benchmark, load
from skill_memory import data as data_module


def official_pickle(batch):
    """Protocol 2 with the NumPy 1 module paths, as in the published archives."""
    raw = pickle.dumps(batch, protocol=2)
    return raw.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")


def cifar10_files(per_batch=20):
    files = {}
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    for n, name in enumerate(names):
        labels = [i % 10 for i in range(per_batch)]
        data = np.full((per_batch, 3072), n, np.uint8)
        data[:, 1024:2048] += 100  # green plane
        data[:, 2048:] += 200  # blue plane
        files[name] = {b"data": data, b"labels": labels}
    return files


def write_folder(root, files):
    folder = root / "cifar-10-batches-py"
    folder.mkdir()
    for name, batch in files.items():
        (folder / name).write_bytes(official_pickle(batch))


def make_archive(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, batch in files.items():
            raw = official_pickle(batch)
            info = tarfile.TarInfo(f"cifar-10-batches-py/{name}")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return hashlib.md5(path.read_bytes()).hexdigest()


@pytest.fixture
def cifar10(tmp_path):
    write_folder(tmp_path, cifar10_files())
    return load("split_cifar10", tmp_path)


def test_cifar10_loading(cifar10):
    assert cifar10.x_train.shape == (100, 3, 32, 32)
    assert cifar10.x_test.shape == (20, 3, 32, 32)
    assert cifar10.x_train.dtype == np.uint8 and cifar10.y_train.dtype == np.int64
    assert cifar10.num_classes == 10
    # batches in order, channels first
    assert cifar10.x_train[::20, 0, 0, 0].tolist() == [0, 1, 2, 3, 4]
    assert cifar10.x_train[0, :, 0, 0].tolist() == [0, 100, 200]


def test_cifar10_preprocessing(cifar10):
    x = cifar10.x_train[:4]
    out = cifar10.normalize(x)
    assert out.dtype == np.float32
    expected = (x[0, :, 0, 0] / 255 - cifar10.mean) / cifar10.std
    np.testing.assert_allclose(out[0, :, 0, 0], expected, rtol=1e-6)
    a = cifar10.augment(x, np.random.default_rng(0))
    b = cifar10.augment(x, np.random.default_rng(0))
    np.testing.assert_array_equal(a, b)
    assert a.shape == out.shape and a.dtype == np.float32
    assert not np.array_equal(a, out)


def test_cifar10_splits(cifar10):
    splits = cifar10.experiences(seed=0, val_size=0.2)
    assert len(splits) == 5
    train = np.concatenate([tr for tr, _ in splits])
    assert len(train) == len(set(train.tolist())) == 80
    classes = [set(cifar10.y_train[tr].tolist()) for tr, _ in splits]
    assert [len(c) for c in classes] == [2] * 5
    assert set().union(*classes) == set(range(10))
    for (_, test), own in zip(splits, classes):
        assert set(cifar10.y_test[test].tolist()) == own
    for (tr, val), own in zip(cifar10.experiences(0, 0.2, "val"), classes):
        assert not set(tr.tolist()) & set(val.tolist()) and len(val) == 4
        assert set(cifar10.y_train[val].tolist()) == own
    for (a, _), (b, _) in zip(splits, cifar10.experiences(seed=0, val_size=0.2)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "change, message",
    [
        ({b"data": np.zeros((20, 3000), np.uint8)}, "uint8"),
        ({b"data": np.zeros((20, 3072), np.float32)}, "uint8"),
        ({b"labels": [0] * 19}, "one label"),
        ({b"labels": [10] * 20}, "one label"),
        ({b"labels": [-1] * 20}, "one label"),
        ({b"labels": [0.5] * 20}, "one label"),
    ],
)
def test_cifar10_rejects_bad_batches(tmp_path, change, message):
    files = cifar10_files()
    files["data_batch_3"] |= change
    write_folder(tmp_path, files)
    with pytest.raises(ValueError, match=message):
        load("split_cifar10", tmp_path)


def test_cifar10_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="download=True"):
        load("split_cifar10", tmp_path)
    files = cifar10_files()
    del files["test_batch"]
    write_folder(tmp_path, files)
    with pytest.raises(FileNotFoundError, match="test_batch"):
        load("split_cifar10", tmp_path)


class Malicious:
    def __reduce__(self):
        return os.system, ("echo unsafe",)


def test_batch_files_cannot_run_code(tmp_path):
    files = cifar10_files()
    files["data_batch_1"] = Malicious()
    write_folder(tmp_path, files)
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load("split_cifar10", tmp_path)


def test_cifar10_download_verifies_and_extracts(tmp_path, monkeypatch):
    archive = tmp_path / "source.tar.gz"
    md5 = make_archive(archive, cifar10_files())
    name, _, folder = data_module.CIFAR["cifar10"]
    monkeypatch.setitem(data_module.CIFAR, "cifar10", (name, md5, folder))
    requested = []

    def fake(url, path):
        requested.append(url)
        path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(urllib.request, "urlretrieve", fake)
    root = tmp_path / "data"
    assert load("split_cifar10", root, download=True).num_classes == 10
    assert requested == [data_module.CIFAR_URL + name]
    assert sorted(p.name for p in root.iterdir()) == [folder, name]


def test_interrupted_download_leaves_nothing(tmp_path, monkeypatch):
    def fail(url, path):
        path.write_bytes(b"half")
        raise OSError("connection lost")

    monkeypatch.setattr(urllib.request, "urlretrieve", fail)
    with pytest.raises(OSError):
        load("split_cifar10", tmp_path, download=True)
    assert not list(tmp_path.iterdir())


def test_checksum_mismatch(tmp_path):
    (tmp_path / "cifar-10-python.tar.gz").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="checksum"):
        load("split_cifar10", tmp_path)
    assert not (tmp_path / "cifar-10-batches-py").exists()


def test_cifar100_loader_reads_the_official_layout(tmp_path):
    folder = tmp_path / "cifar-100-python"
    folder.mkdir()
    for split in ("train", "test"):
        batch = {
            b"data": np.zeros((200, 3072), np.uint8),
            b"fine_labels": list(range(100)) * 2,
        }
        (folder / split).write_bytes(official_pickle(batch))
    bm = load("split_cifar100", tmp_path)
    assert bm.x_train.shape == (200, 3, 32, 32) and len(bm.experiences(0)) == 20


def test_digits_and_unknown_name():
    pytest.importorskip("sklearn")
    bm = load("split_digits")
    assert bm.x_train.shape == (1400, 1, 8, 8) and len(bm.experiences(0)) == 5
    with pytest.raises(ValueError, match="unknown benchmark"):
        load("split_nothing")
    with pytest.raises(ValueError):
        load("split_digits", n_experiences=0)


@pytest.mark.parametrize(
    "field, value",
    [
        ("x_train", np.zeros((4, 8, 8))),
        ("y_train", np.array([0, 0, 2, 2])),
        ("y_test", np.array([0, 1, 2, 3])),
        ("mean", (0.0, 0.0)),
        ("std", (0.0,)),
        ("n_experiences", 3),
    ],
)
def test_invalid_benchmarks(field, value):
    x, y = np.zeros((4, 1, 8, 8), np.uint8), np.array([0, 0, 1, 1])
    args = {"name": "t", "x_train": x, "y_train": y, "x_test": x, "y_test": y}
    args |= {"mean": (0.0,), "std": (1.0,)}
    args |= {"n_experiences": 2, field: value}
    with pytest.raises(ValueError):
        Benchmark(**args)


@pytest.mark.parametrize("kwargs", [{"val_size": 1}, {"split": "train"}])
def test_invalid_split(toy, kwargs):
    with pytest.raises(ValueError):
        toy.experiences(0, **kwargs)


def write_idx(path, array):
    header = bytes([0, 0, 8, array.ndim])
    header += b"".join(n.to_bytes(4, "big") for n in array.shape)
    path.write_bytes(header + array.astype(np.uint8).tobytes())


def test_mnist_loader(tmp_path):
    for split in ("train", "t10k"):
        images = np.full((20, 28, 28), 7, np.uint8)
        write_idx(tmp_path / f"{split}-images-idx3-ubyte", images)
        write_idx(tmp_path / f"{split}-labels-idx1-ubyte", np.arange(20) % 10)
    bm = load("split_mnist", tmp_path)
    assert bm.x_train.shape == (20, 1, 32, 32) and bm.num_classes == 10
    np.testing.assert_allclose(bm.normalize(bm.x_train), 7 / 255, rtol=1e-5)


def test_tinyimagenet_loader(tmp_path):
    image = pytest.importorskip("PIL.Image")
    base = tmp_path / "tiny-imagenet-200"
    (base / "val" / "images").mkdir(parents=True)
    (base / "wnids.txt").write_text("n2\nn1\n")
    for wnid in ("n1", "n2"):
        folder = base / "train" / wnid / "images"
        folder.mkdir(parents=True)
        image.new("L", (64, 64)).save(folder / "a.JPEG")
    image.new("RGB", (64, 64)).save(base / "val" / "images" / "v.JPEG")
    (base / "val" / "val_annotations.txt").write_text("v.JPEG\tn2\t0\t0\t1\t1\n")
    bm = load("split_tinyimagenet", tmp_path, n_experiences=2)
    assert bm.x_train.shape == (2, 3, 64, 64) and bm.y_test.tolist() == [1]


def test_old_python_extraction_refuses_paths_outside_the_target(tmp_path, monkeypatch):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("../escaped")
        tar.addfile(info, io.BytesIO(b""))
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    (tmp_path / "out").mkdir()
    with pytest.raises(RuntimeError, match="unsafe"):
        data_module._extract(archive, tmp_path / "out")
    assert not (tmp_path / "escaped").exists()

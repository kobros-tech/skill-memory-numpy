"""Check the NumPy port against the original torch code (needs torch).

    python audit/parity_torch.py PATH_TO_OCL_SURVEY PATH_TO_OLD_SKILL_MEMORY_REPO
"""

import ast
import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ocl, old = map(Path, sys.argv[1:3])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(ocl / "src" / "toolkit"))
from slim_resnet18 import SlimResNet18 as TorchNet  # noqa: E402

import skill_memory.nn as N  # noqa: E402
from skill_memory.decision import find_best_skill  # noqa: E402


def copy_weights(t, n):
    tm = [m for m in t.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
    nm = [m for _, m in n.modules() if m.params]
    assert len(tm) == len(nm)
    pairs = []
    for a, b in zip(tm, nm):
        if isinstance(a, nn.BatchNorm2d):
            m = [("g", a.weight), ("b", a.bias), ("mean", a.running_mean), ("var", a.running_var)]
        else:
            m = [("w", a.weight)] + ([("b", a.bias)] if a.bias is not None else [])
        for key, tensor in m:
            store = b.params if key in b.params else b.buffers
            assert store[key].shape == tuple(tensor.shape), (key, store[key].shape, tensor.shape)
            store[key] = tensor.detach().numpy().copy()
            pairs.append((b, key, tensor))
    return pairs


for size in (32, 64):
    torch.manual_seed(0)
    base = TorchNet(100, (size, size, 3))
    data = [(torch.randn(10, 3, size, size), torch.randint(0, 100, (10,))) for _ in range(5)]

    def torch_run(dtype):
        model = copy.deepcopy(base).to(dtype)
        opt = torch.optim.SGD(model.parameters(), lr=0.06)
        losses = []
        for x, y in data:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(dtype)), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return np.array(losses)

    def numpy_run(dtype):
        N.DTYPE = dtype
        model = N.SlimResNet18(100, 3, size)
        copy_weights(base, model)
        for _, module in model.modules():
            for store in (module.params, module.buffers):
                for key in store:
                    store[key] = store[key].astype(dtype)
        return np.array([model.train_step(x.numpy().astype(dtype), y.numpy(), 0.06)
                         for x, y in data])

    reference = torch_run(torch.float64)
    for name, losses in (("torch32", torch_run(torch.float32)),
                         ("numpy32", numpy_run(np.float32)),
                         ("numpy64", numpy_run(np.float64))):
        print(f"{size}px {name}: max loss gap vs torch64 = {np.abs(losses - reference).max():.1e}")

source = (old / "skill_memory" / "cl" / "decision.py").read_text()
wanted = ("_strongest_candidates", "find_best_skill")
namespace = {"Any": object}
exec("from __future__ import annotations\n" + "\n".join(
    ast.get_source_segment(source, node) for node in ast.parse(source).body
    if isinstance(node, ast.FunctionDef) and node.name in wanted), namespace)

r = random.Random(0)
for _ in range(100_000):
    results = [{"skill": i, "chance": r.choice([0, 0.1]), "old_accuracy": r.random(),
                "new_score": r.choice([r.random(), 0.95, 1]),
                "new_accuracy": r.choice([r.random(), 1])}
               for i in range(r.randint(0, 6))]
    floor = r.choice([None, 0.9, 0.5])
    assert namespace["find_best_skill"](results, 0.05, floor) is find_best_skill(results, 0.05, floor)
print("find_best_skill: 100000 random cases identical")

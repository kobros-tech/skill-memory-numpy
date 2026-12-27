"""REUSE/SCRATCH parity: original decide_class vs this package, on random skills.

Lockstep Split MNIST never lets a new class REUSE a skill (one-class skills do
not fit other classes), so the safety rule is exercised here instead: random
skill weights, several classes per skill, identical probe data, float64.

    python audit/match_decisions.py [CASES]     # env with skill-memory 0.1.4
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avalanche.benchmarks.utils import as_classification_dataset
from skill_memory.cl.decision import decide_class
from skill_memory.cl.skill_registry import ClassRecord, ExperienceClassMap, SkillMemory
from torch import nn

# keep the original imported above, then load this package under another name
import importlib.util

root = Path(__file__).resolve().parents[1] / "skill_memory"
spec = importlib.util.spec_from_file_location(
    "numpy_sm", root / "__init__.py", submodule_search_locations=[str(root)])
new = importlib.util.module_from_spec(spec)
sys.modules["numpy_sm"] = new
spec.loader.exec_module(new)
import numpy_sm.learner as L  # noqa: E402
import numpy_sm.nn as N  # noqa: E402

N.DTYPE = L.DTYPE = np.float64
torch.set_default_dtype(torch.float64)
FEATURES, CLASSES, HIDDEN = 6, 12, 8


def net():
    return nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, CLASSES))


def dataset(x, y):
    data = torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y))
    data.targets = y.tolist()
    return SimpleNamespace(dataset=as_classification_dataset(data))


def state_for_numpy(state):
    return {"0.w": state["0.weight"].numpy(), "0.b": state["0.bias"].numpy(),
            "1.w": state["2.weight"].numpy(), "1.b": state["2.bias"].numpy()}


cases = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
reused = over_five = differs_without_cap = 0
for case in range(cases):
    rng = np.random.default_rng(case)
    torch.manual_seed(case)
    skills = int(rng.integers(1, 10))
    owned = [list(range(i, i + 1)) for i in range(skills)]
    if skills > 1 and rng.random() < 0.5:  # one skill owning two classes
        owned[0].append(skills)
    target = CLASSES - 1
    samples = {c: rng.normal(size=(int(rng.integers(1, 12)), FEATURES))
               for c in [o for classes in owned for o in classes] + [target]}
    floor = [None, 0.9, 0.0, 0.05][int(rng.integers(4))]
    margin = [0.0, 0.05, 0.3][int(rng.integers(3))]

    memory, class_map, states = SkillMemory(200), ExperienceClassMap(), []
    for classes in owned:
        slot = memory.allocate()
        state = {k: v.clone() for k, v in net().state_dict().items()}
        state["2.weight"] *= float(rng.choice([1, 4, 12]))  # some confident skills
        state["2.bias"][target] += float(rng.choice([0, 3, 8]))
        state["2.bias"][classes[0]] += float(rng.choice([0, 3, 8]))
        memory.store(slot, state, metadata={})
        states.append(state)
        for c in classes:
            class_map.record(ClassRecord(experience_index=0, class_id=c,
                                         decision="scratch", skill=slot))
    old = [c for classes in owned for c in classes]
    seen = [dataset(np.concatenate([samples[c] for c in old]),
                    np.concatenate([np.full(len(samples[c]), c) for c in old]))]
    current = dataset(samples[target], np.full(len(samples[target]), target))

    for cap in (5, None):
        theirs = decide_class(
            SimpleNamespace(model=net(), device=torch.device("cpu")), current, target,
            memory, class_map, 64, 5, 0, seen, margin, floor, None, lambda _: None,
            max_safety_candidates=cap or 1000)  # 0.1.4 pinned has no None

        mine = L.SkillMemoryLearner(
            lambda r: N.MLP(FEATURES, CLASSES, HIDDEN, rng=r), score_floor=floor,
            forgetting_margin=margin, max_safety_candidates=cap)
        for classes, state in zip(owned, states):
            slot = mine.skills.add(state_for_numpy(state), classes[0])
            for c in classes[1:]:
                mine.skills.assign(slot, c)
        for c in old:
            mine.memory.items[c] = list(samples[c])
        mine.completed_classes = set(old)
        results = mine._probe(target, samples[target])
        best = L.find_best_skill(results, margin, floor)

        expected = {r["skill"]: r for r in theirs["results"]}
        assert set(expected) == {r["skill"] for r in results}, (case, cap)
        for r in results:
            for key in ("new_score", "new_accuracy", "old_accuracy", "chance"):
                assert abs(r[key] - expected[r["skill"]][key]) < 1e-7, (case, cap, key)
        assert (None if best is None else best["skill"]) == theirs["skill"], (case, cap)
        if cap == 5:
            capped = theirs["skill"]
            reused += capped is not None
            over_five += skills > 5
        else:
            differs_without_cap += theirs["skill"] != capped
print(f"{cases} cases x (cap 5, no cap): identical probes and decisions. "
      f"REUSE in {reused} cases, more than 5 skills in {over_five}, "
      f"cap changed the decision in {differs_without_cap}")

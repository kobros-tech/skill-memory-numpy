"""Lockstep check: original torch/Avalanche package vs this NumPy package, Split MNIST.

  1. record: env with the ORIGINAL skill-memory 0.1.4 + avalanche 0.6.0
  2. replay: same env; imports THIS package from the folder above

    python audit/match_original.py record OCL_SURVEY DATA_DIR TRACE.pt
    python audit/match_original.py replay OCL_SURVEY DATA_DIR TRACE.pt [FIRST]

FIRST skips the classifier comparison before that experience.

Both run in float64 and the replay receives the original's chunks, initial
weights and shuffle orders, so weights must agree to rounding error.
DATA_DIR holds MNIST/raw/*. 100 test images per class. Environment variables:
SEED (record) and PER_CLASS (train images per class, default 80; use the same
value for both stages).
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PER_CLASS = int(os.environ.get("PER_CLASS", 80))
TEST_PER_CLASS, EXPERIENCES = 100, 5
SEED = int(os.environ.get("SEED", 0))  # used by record only
stage, ocl, data, trace_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.append(str(ocl / "src" / "toolkit"))
from slim_resnet18 import SlimResNet18 as TorchNet  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def cpu_copy(state):
    return {k: v.detach().clone() for k, v in state.items()}


def record():
    from avalanche.benchmarks import benchmark_with_validation_stream, with_classes_timeline
    from avalanche.benchmarks.classic import SplitMNIST, cmnist
    from avalanche.benchmarks.scenarios.online import split_online_stream
    from avalanche.evaluation.metrics import accuracy_metrics
    from avalanche.training.plugins import EvaluationPlugin
    from skill_memory import SkillMemoryStrategy
    from torchvision import transforms

    get = cmnist.get_mnist_dataset

    def subset(root):
        sets = get(root)
        for ds, count in zip(sets, (PER_CLASS, TEST_PER_CLASS)):
            keep = torch.cat([torch.where(ds.targets == c)[0][:count] for c in range(10)])
            ds.data, ds.targets = ds.data[keep], ds.targets[keep]
        return sets

    cmnist.get_mnist_dataset = subset
    to_double = transforms.Compose([transforms.Resize((32, 32)),
                                    transforms.Lambda(lambda x: x.double())])
    random.seed(SEED)  # Avalanche's online splitter shuffles chunks with it
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    bm = SplitMNIST(EXPERIENCES, seed=SEED, train_transform=to_double,
                    eval_transform=to_double, dataset_root=data)
    bm = benchmark_with_validation_stream(bm, validation_size=0.05, shuffle=True)

    trace = {"chunks": [], "evaluator_inits": [], "eval": [], "decisions": []}

    def net():
        return TorchNet(nclasses=10, input_size=(32, 32, 1))

    def evaluator_factory():
        model = net()
        trace["evaluator_inits"].append(cpu_copy(model.state_dict()))
        return model

    model = net()
    trace["skill_init"] = cpu_copy(model.state_dict())
    logger = EvaluationPlugin(accuracy_metrics(experience=True, stream=True), loggers=[])
    strategy = SkillMemoryStrategy(
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        criterion=nn.CrossEntropyLoss(), evaluator=logger,
        evaluator_model_factory=evaluator_factory, train_mb_size=10, train_epochs=3,
        class_train_epochs=1, class_train_batch_size=64, eval_memory_per_class=20,
        eval_memory_seed=0, eval_epochs=3, eval_batch_size=10, eval_mb_size=128,
        eval_learning_rate=0.0598728574654861, probe_seed=0, verbose=False, device="cpu")

    plugin = strategy.plugin
    before = plugin.before_training_exp

    def spy(s, **kwargs):
        ds = s.experience.dataset
        items = [ds[i] for i in range(len(ds))]
        trace["chunks"].append((torch.stack([i[0] for i in items]),
                                torch.tensor([int(i[1]) for i in items]),
                                bool(s.experience.is_last_subexp), len(trace["eval"])))
        return before(s, **kwargs)

    plugin.before_training_exp = spy
    record_class = plugin.class_map.record

    def note(rec):
        trace["decisions"].append((rec.class_id, rec.decision, rec.skill))
        record_class(rec)

    plugin.class_map.record = note
    for t, experience in enumerate(bm.train_stream):
        stream = with_classes_timeline(split_online_stream(
            [experience], experience_size=10, shuffle=True, drop_last=False,
            access_task_boundaries=True))
        strategy.train(stream, num_workers=0, drop_last=True)
        test = bm.test_stream[: t + 1]
        metrics = strategy.eval(test)
        evaluator = strategy.ml_evaluation_plugin.model.eval()
        tests = []
        for exp in test:
            items = [exp.dataset[i] for i in range(len(exp.dataset))]
            x = torch.stack([i[0] for i in items])
            with torch.no_grad():
                tests.append((x, torch.tensor([int(i[1]) for i in items]),
                              evaluator(x).argmax(1)))
        reported = [v for k, v in metrics.items() if k.startswith("Top1_Acc_Stream")][0]
        trace["eval"].append({"tests": tests, "weights": cpu_copy(evaluator.state_dict()),
                              "reported": float(reported),
                              "decisions": len(trace["decisions"]),
                              "skills": [cpu_copy(plugin.memory.state(s))
                                         for s in sorted(plugin.memory.slots())]})
        print(f"original: experience {t + 1} accuracy {reported:.4f}", flush=True)
    trace["skills"] = {slot: (sorted(plugin.class_map.classes_for_skill(slot)),
                              cpu_copy(plugin.memory.state(slot)))
                       for slot in sorted(plugin.memory.slots())}
    trace["memory"] = [(m.class_id, m.inputs, m.targets) for m in plugin.eval_memory]
    torch.save(trace, trace_path)


def replay():
    # the ORIGINAL package is installed under the same name, so load ours first
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import skill_memory.learner as L
    import skill_memory.nn as N
    from skill_memory.protocol import average_forgetting

    N.DTYPE = L.DTYPE = np.float64
    trace = torch.load(trace_path, weights_only=False)

    def to_numpy(state):
        """torch state_dict -> {numpy layer: values}, matched by module order."""
        source = TorchNet(nclasses=10, input_size=(32, 32, 1))
        source.load_state_dict(state)
        target = N.SlimResNet18(10, 1, 32, rng=np.random.default_rng(0))
        torch_modules = [m for m in source.modules()
                         if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
        layers = [m for _, m in target.modules() if m.params]
        for a, b in zip(torch_modules, layers, strict=True):
            if isinstance(a, nn.BatchNorm2d):
                b.params = {"g": a.weight.detach().numpy().copy(),
                            "b": a.bias.detach().numpy().copy()}
                b.buffers = {"mean": a.running_mean.numpy().copy(),
                             "var": a.running_var.numpy().copy()}
            else:
                b.params = {"w": a.weight.detach().numpy().copy()}
                if a.bias is not None:
                    b.params["b"] = a.bias.detach().numpy().copy()
        return target

    class TorchShuffle:
        """The permutations a seeded, shuffled torch DataLoader yields."""

        def start(self, n):
            loader = torch.utils.data.DataLoader(
                torch.arange(n), batch_size=10, shuffle=True,
                generator=torch.Generator().manual_seed(0))
            self.orders = iter([torch.cat(list(loader)).numpy() for _ in range(3)])

        def permutation(self, n):
            if self.orders is None:
                self.start(n)
            return next(self.orders)

    shuffle, inits, built = TorchShuffle(), iter(trace["evaluator_inits"]), []

    def factory(rng):
        built.append(None)
        if len(built) <= 2:  # class-count probe, then the skill worker
            return to_numpy(trace["skill_init"])
        shuffle.orders = None
        return to_numpy(next(inits))

    learner = L.SkillMemoryLearner(factory)  # every setting is the package default
    learner.fit_rng = shuffle
    first_classifier = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    history, position, worst, mismatched, total = [], 0, 0.0, 0, 0
    decisions_ok, worst_skill, differing = True, 0.0, []
    for t, expected in enumerate(trace["eval"]):
        while position < len(trace["chunks"]) and trace["chunks"][position][3] == t:
            x, y, last, _ = trace["chunks"][position]
            learner.learn_chunk(x.numpy(), y.numpy())
            if last:
                learner.end_experience()
            position += 1
        done = expected["decisions"]
        same = learner.decisions == trace["decisions"][:done]
        skill_gap = max(np.abs(v - to_numpy(state).state()[k]).max()
                        for mine, state in zip(learner.skills.states, expected["skills"], strict=True)
                        for k, v in mine.items())
        decisions_ok &= same
        worst_skill = max(worst_skill, skill_gap)
        print(f"experience {t + 1}: {done} decisions identical {same}, "
              f"skill weight gap {skill_gap:.1e}", flush=True)
        if t + 1 < first_classifier:  # optional 5th argument, for short time limits
            next(inits)
            continue
        learner.consolidate()
        reference = to_numpy(expected["weights"]).state()
        gap = max(np.abs(v - reference[k]).max() for k, v in learner.model.state().items())
        worst = max(worst, gap)
        correct = []
        for x, y, predicted in expected["tests"]:
            mine = learner.predict(x.numpy())
            mismatched += int((mine != predicted.numpy()).sum())
            total += len(mine)
            correct.append(mine == y.numpy())
        differing.append(mismatched - sum(differing))
        history.append([float(c.mean()) for c in correct])
        accuracy = float(np.concatenate(correct).mean())
        print(f"numpy:    experience {t + 1} accuracy {accuracy:.4f} (original "
              f"{expected['reported']:.4f}), classifier weight gap {gap:.1e}", flush=True)

    ids = sorted(trace["memory"], key=lambda m: m[0])
    x, y = learner.memory.arrays()
    ox = np.concatenate([m[1].numpy() for m in ids])
    print(f"memory: original {len(ox)} numpy {len(x)} identical "
          f"{x.shape == ox.shape and np.array_equal(x, ox)}")
    print(f"skills: original {len(trace['skills'])} numpy {len(learner.skills)} same classes "
          f"{[v[0] for v in trace['skills'].values()] == [sorted(c) for c in learner.skills.classes]}")
    gap = max(np.abs(v - to_numpy(state).state()[k]).max()
              for slot, (_, state) in trace["skills"].items()
              for k, v in learner.skills.states[slot].items())
    print(f"skill weight gap {gap:.1e}; classifier weight gap {worst:.1e}; "
          f"different predictions {mismatched}/{total}; "
          + (f"forgetting {average_forgetting(history):.4f}" if first_classifier == 1 else ""))

    print(f"DECISIONS identical={decisions_ok} count={len(learner.decisions)} "
          f"skill_weight_gap={worst_skill:.1e}")
    print(f"CLASSIFIER differing_predictions_per_experience={differing} of {total} "
          f"max_weight_gap={worst:.1e}")

{"record": record, "replay": replay}[stage]()

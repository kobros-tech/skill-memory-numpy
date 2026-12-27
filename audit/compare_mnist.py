"""Independent runs, original vs this package, Split MNIST (MLP, 399 train per class (400 would hit an Avalanche splitter bug)).

    python audit/compare_mnist.py SIDE METHOD SEED DATA_DIR
    SIDE: original (needs skill-memory 0.1.4 + avalanche 0.6.0) or numpy
    METHOD: skill_memory or er (ocl_survey MNIST settings: memory 1000, lr 0.1)

Each side uses its own data pipeline, random numbers and training code.
"""

import sys
from pathlib import Path

import numpy as np

side, method, seed, data = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
PER_CLASS, HIDDEN = 399, 64


def numpy_run():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import skill_memory as sm
    from skill_memory.data import load

    bm = load("split_mnist", data)
    keep = np.concatenate([np.flatnonzero(bm.y_train == c)[:PER_CLASS] for c in range(10)])
    bm.x_train, bm.y_train = bm.x_train[keep], bm.y_train[keep]

    def factory(rng):
        return sm.MLP(1024, 10, HIDDEN, rng=rng)

    if method == "er":
        learner = sm.ERLearner(factory, total=1000, lr=0.1, augment=bm.augment, seed=seed)
    else:
        learner = sm.SkillMemoryLearner(factory, augment=bm.augment, seed=seed)
    result = sm.run_protocol(learner, bm, seed=seed, log=lambda _: None)
    return result["final_accuracy"], result["average_forgetting"], result["samples_retained"]


def original_run():
    import torch
    from avalanche.benchmarks import benchmark_with_validation_stream, with_classes_timeline
    from avalanche.benchmarks.classic import SplitMNIST, cmnist
    from avalanche.benchmarks.scenarios.online import split_online_stream
    from avalanche.evaluation.metrics import accuracy_metrics
    from avalanche.models.dynamic_modules import IncrementalClassifier
    from avalanche.training import Naive
    from avalanche.training.plugins import EvaluationPlugin, ReplayPlugin
    from avalanche.training.storage_policy import ClassBalancedBuffer
    from torch import nn
    from torchvision import transforms

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    get = cmnist.get_mnist_dataset

    def subset(root):
        train, test = get(root)
        keep = torch.cat([torch.where(train.targets == c)[0][:PER_CLASS] for c in range(10)])
        train.data, train.targets = train.data[keep], train.targets[keep]
        return train, test

    cmnist.get_mnist_dataset = subset
    resize = transforms.Resize((32, 32))
    bm = SplitMNIST(5, seed=seed, train_transform=resize, eval_transform=resize,
                    dataset_root=data)
    bm = benchmark_with_validation_stream(bm, validation_size=0.05, shuffle=True)

    def mlp(head):
        return nn.Sequential(nn.Flatten(), nn.Linear(1024, HIDDEN), nn.ReLU(), head)

    logger = EvaluationPlugin(accuracy_metrics(experience=True, stream=True), loggers=[])
    common = dict(criterion=nn.CrossEntropyLoss(), evaluator=logger, train_mb_size=10,
                  train_epochs=3, eval_mb_size=128, device="cpu")
    if method == "er":
        model = mlp(IncrementalClassifier(HIDDEN, 1))
        buffer = ClassBalancedBuffer(max_size=1000, adaptive_size=True)
        replay = ReplayPlugin(mem_size=1000, batch_size_mem=10, storage_policy=buffer)
        strategy = Naive(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                         plugins=[replay], **common)
    else:
        from skill_memory import SkillMemoryStrategy
        model = mlp(nn.Linear(HIDDEN, 10))
        strategy = SkillMemoryStrategy(
            model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            evaluator_model_factory=lambda: mlp(nn.Linear(HIDDEN, 10)),
            class_train_epochs=1, eval_memory_per_class=20, eval_epochs=3, eval_batch_size=10,
            eval_learning_rate=0.0598728574654861, probe_seed=0, verbose=False, **common)

    history = []
    for t, experience in enumerate(bm.train_stream):
        stream = with_classes_timeline(split_online_stream(
            [experience], experience_size=10, shuffle=True, drop_last=False,
            access_task_boundaries=True))
        strategy.train(stream, num_workers=0, drop_last=True)
        metrics = strategy.eval(bm.test_stream[: t + 1])
        stream_accuracy = next(v for k, v in metrics.items() if k.startswith("Top1_Acc_Stream"))
        tasks = [next(v for k, v in metrics.items()
                      if k.startswith("Top1_Acc_Exp") and k.endswith(f"Exp{i:03d}"))
                 for i in range(t + 1)]
        history.append(tasks)
    forgetting = np.mean([max(h[i] for h in history if i < len(h)) - history[-1][i]
                          for i in range(5)])
    if method == "er":
        retained = len(replay.storage_policy.buffer)
    else:
        retained = sum(m.size for m in strategy.plugin.eval_memory)
    return stream_accuracy, forgetting, retained


accuracy, forgetting, retained = (numpy_run if side == "numpy" else original_run)()
print(f"RESULT {side} {method} {seed} {accuracy:.4f} {forgetting:.4f} {retained}")

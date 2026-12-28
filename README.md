# skill-memory

Rehearsal-based continual learning in plain NumPy. The package provides two
strategies that work with any model implementing a five-member interface:

- **`RetrainLearner`** keeps a memory of past samples and trains a fresh
  classifier from it when a prediction is needed.
- **`ERLearner`** is an experience-replay baseline that learns online.

The only runtime dependency is NumPy. Python 3.10 to 3.13.

**On CIFAR-100 with 2,000 stored samples and the settings below, ER is far more
accurate than retraining.** See [CIFAR-100 results](#cifar-100-results) before
choosing a strategy.

## Install

```bash
git clone https://github.com/kobros-tech/skill-memory-numpy
cd skill-memory-numpy
pip install .              # NumPy only
pip install ".[digits]"    # adds the offline split_digits benchmark
pip install ".[images]"    # adds Pillow, for TinyImageNet
```

## Quick start

```python
import numpy as np
from skill_memory import MLP, RetrainLearner

rng = np.random.default_rng(0)
x = rng.normal(size=(200, 16))
y = (x[:, 0] > 0).astype(int)

learner = RetrainLearner(
    lambda rng: MLP(16, num_classes=2, lr=0.05, rng=rng), total=100, seed=0
)
for start in range(0, len(y), 10):
    learner.learn_chunk(x[start : start + 10], y[start : start + 10])
learner.end_experience()  # a task boundary
predictions = learner.predict(x)
```

## Use your own model

A model needs `num_classes`, `learn`, `logits`, `get_state` and `set_state`.
There is no base class to inherit.

```python
from skill_memory import RetrainLearner, check_model

check_model(my_factory, x_sample, y_sample)  # raises if the contract is broken
learner = RetrainLearner(my_factory)  # my_factory(rng) -> model
```

Two complete examples run the same strategy with different models:

- [`examples/quickstart_mlp.py`](examples/quickstart_mlp.py): the bundled MLP.
- [`examples/custom_model.py`](examples/custom_model.py): a nearest-mean
  classifier written from scratch, with no gradients.

## Command line

```bash
python -m skill_memory                                   # split_digits demo
python -m skill_memory --method er --memory 200
python -m skill_memory --benchmark split_cifar10 --download
python -m skill_memory.report results --out comparison   # summarise run CSVs
```

The bundled models are CPU-only NumPy. Training `SlimResNet18` on a CIFAR
benchmark takes hours.

## Comparison runs in CI

[`.github/workflows/compare.yml`](.github/workflows/compare.yml) trains every
method on every seed in parallel and uploads one artifact,
`comparison-<benchmark>-<run number>`, with `results.csv`, `summary.csv` and
`summary.md`. It fails if a run does not finish. It runs automatically on pushes to
`main`, not for pull requests.

It runs CIFAR-100, seeds 0 to 4, and the methods `er` and `per_chunk`. To change
this, edit `env` at the top of the workflow: `total` retrains on a memory of ER's
size, and `SPLIT: val` is for tuning.

To plot an artifact, run `pip install ".[analysis]"`, install Jupyter, and open
[`notebooks/analyze_comparison.ipynb`](notebooks/analyze_comparison.ipynb).

## CIFAR-100 results

20 tasks, `SlimResNet18`, 3 epochs, measured with the 0.5.0 code. The classifier
and ER code paths are unchanged since.

Five seeds, unequal memory:

| method      | samples retained | accuracy       | forgetting     |
| ----------- | ---------------- | -------------- | -------------- |
| `per_chunk` | 47,500           | 32.89 ± 0.88 % | 10.80 ± 1.59 % |
| ER          | 2,000            | 29.17 ± 1.96 % | 31.04 ± 1.69 % |

One seed (0), equal memory:

| method  | samples retained | accuracy | forgetting |
| ------- | ---------------- | -------- | ---------- |
| `total` | 2,000            | 4.49 %   | 15.48 %    |
| ER      | 2,000            | 28.57 %  | 31.75 %    |

`per_chunk` keeps every training sample, so it retrains on everything seen so
far. Read it as a reference, not as a bounded-memory method. The low forgetting
of `total` goes with very low accuracy.

## Documentation

- [Architecture](docs/architecture.md)
- [Model interface](docs/model-interface.md)
- [API reference](docs/api.md)
- [Datasets, including CIFAR-10](docs/datasets.md)

## Development

```bash
pip install -e ".[dev,digits]"
pre-commit install
pre-commit run --all-files   # two hooks need Docker
pytest
mypy
```

## License

MIT. See [LICENSE](LICENSE).

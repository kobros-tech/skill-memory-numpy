# skill-memory

Continual learning in plain NumPy. The package provides the Skill Memory
strategy and an experience-replay (ER) baseline, both of which work with any
model that implements a five-member interface.

The only runtime dependency is NumPy. Python 3.10 to 3.13.

## Read this first: what skills do

Skill Memory keeps two things:

- **Skills:** a stored model state per class or group of classes, with a rule
  that decides whether a new class reuses a skill or starts a new one.
- **A classifier:** a fresh model trained on a rehearsal memory.

**Every prediction comes from the classifier. Skills do not affect predictions.**
With `use_skills=False` the classifier is bit-identical and training is cheaper.
Keep skills on if you want the REUSE/SCRATCH decisions or the stored states;
turn them off if you only need predictions.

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
from skill_memory import MLP, SkillMemoryLearner

rng = np.random.default_rng(0)
x = rng.normal(size=(200, 16))
y = (x[:, 0] > 0).astype(int)

learner = SkillMemoryLearner(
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
from skill_memory import SkillMemoryLearner, check_model

check_model(my_factory, x_sample, y_sample)  # raises if the contract is broken
learner = SkillMemoryLearner(my_factory)  # my_factory(rng) -> model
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

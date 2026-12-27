# skill-memory 0.4

Small continual-learning package in plain NumPy: the Skill Memory strategy, an
experience-replay (ER) baseline, and the split benchmarks from `ocl_survey`.
No PyTorch, no Avalanche.

**Read `CHANGES.md` before quoting any result.** The default matches 0.1.4,
which keeps every sample. Skills do not take part in
predictions. `REVIEW.md` is the review of 0.2 and earlier.

## Install

```bash
pip install .            # NumPy only
pip install ".[digits]"  # offline demo benchmark
pip install ".[images]"  # TinyImageNet
pip install ".[dev]" && pytest
```

## Run

```bash
python -m skill_memory                                    # digits demo
python -m skill_memory --benchmark split_cifar100 --download --seeds 0 1 2 3 4
python -m skill_memory --benchmark split_cifar100 --method er --seeds 0 1 2 3 4
python -m skill_memory.report results --out comparison --expect-runs 10
```

| `--retention` | memory | use it to |
|---|---|---|
| `per_chunk` (default) | every sample at chunk size 10 | reproduce the ocl_survey results |
| `total` | `--memory` samples | compare with ER at equal memory |
| `per_class` | `--per-class` per class | fixed budget per class |

`--split val` scores on held-out training data, for tuning (`--lr`, `--epochs`,
`--er-lr`, `--er-passes`).

## Compare in CI

A push runs `er` and `original` on CIFAR-100 with 5 seeds and uploads one
artifact with `results.csv`, `summary.csv` and `summary.md`. `original` runs
with `--no-skills` (identical predictions). Jobs are capped at 340 minutes;
`original` is estimated to need about 5 hours, which is close to that cap.
Plot the artifact with `notebooks/analyze_comparison.ipynb`.

## Use from Python

```python
from skill_memory import SkillMemoryLearner, SlimResNet18, run_protocol
from skill_memory.data import load

bm = load("split_cifar100", "data", download=True)
learner = SkillMemoryLearner(
    lambda rng: SlimResNet18(bm.num_classes, rng=rng),
    retention="total", total=2000, augment=bm.augment, seed=0,
)
result = run_protocol(learner, bm, seed=0)

# or on your own stream (integer labels in [0, num_classes))
learner.learn_chunk(x_batch, y_batch)
learner.end_experience()          # at a task boundary
learner.predict(x_normalised)     # retrains the classifier if memory changed
learner.model.save("model.npz")
```

## Settings that change the meaning of a result

| setting | values | meaning |
|---|---|---|
| `retention` | `total` (default) | fixed budget of `total` samples, comparable with ER |
| | `per_class` | at most `per_class` samples per class |
| `use_skills` | `True` (default) / `False` | skill snapshots on or off; predictions are identical |

## Benchmarks

`split_cifar100`, `split_cifar10`, `split_mnist`, `split_tinyimagenet`,
`split_digits`. MNIST and TinyImageNet files must already be under `--data`.

Not ported: ImageNet, MiniImageNet, and the other `ocl_survey` strategies.
Class order and splits come from NumPy seeds, so they differ from Avalanche's:
compare methods inside this package, not seed by seed with old runs.

## Speed

CPU only. Extrapolated from step timings on one 2.1 GHz Xeon core, a CIFAR-100
seed with default settings takes about 70 min for ER and 45 min for Skill
Memory. More classifier epochs add to the latter.

# skill-memory 0.3

Small continual-learning package in plain NumPy: the Skill Memory strategy, an
experience-replay (ER) baseline, and the split benchmarks from `ocl_survey`.
No PyTorch, no Avalanche.

**Read `CHANGES.md` before quoting any result.** Skills do not take part in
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
python -m skill_memory                                   # digits demo, seconds
python -m skill_memory --method er --memory 200
python -m skill_memory --method er --memory 2000 --benchmark split_cifar100 \
       --download --seeds 0 1 2 3 4
python -m skill_memory --memory 2000 --benchmark split_cifar100 --seeds 0 1 2 3 4
python -m skill_memory.report results --out comparison --expect-runs 10
```

Each run writes `results/run_<benchmark>_<method>_seed<N>.csv`.

## Compare in CI

`.github/workflows/compare.yml` runs every method on every seed and uploads one
artifact, `comparison-<benchmark>-<run number>`:

- `results.csv`: accuracy per task after each experience, for every run
- `summary.csv`, `summary.md`: mean and std over complete runs

A push runs ER and Skill Memory on the real CIFAR-100 dataset with 5 seeds
(10 jobs). The first job downloads it and checks its size. To spend less, start
the workflow by hand (Actions, "Compare", Run workflow) with seeds `[0]`.
`split_digits` is a quick plumbing check, chosen the same way. The duration on
GitHub runners has not been measured; each job is capped at 6 hours.

To analyse, download the artifact and open `notebooks/analyze_comparison.ipynb`.
The same steps work without CI:

```bash
python -m skill_memory --benchmark split_cifar100 --download --method er --seeds 0 1 2
python -m skill_memory --benchmark split_cifar100 --seeds 0 1 2
python -m skill_memory.report results --out comparison
```

## Tune first, on validation data

Both methods hold out 5% of each training class. Try settings with `--split val`,
then run the chosen ones once with `--split test`. ER takes `--er-lr` and
`--er-passes`; Skill Memory takes `--lr` and `--epochs`. Give both a similar
number of trials.

```bash
python -m skill_memory --benchmark split_cifar100 --split val --epochs 20 --out tuning
python -m skill_memory --benchmark split_cifar100 --split val --method er --er-lr 0.03 --out tuning
python -m skill_memory.report tuning --out tuning-summary
```

To analyse, download the artifact and open `notebooks/analyze_comparison.ipynb`.
The same steps work without CI:

```bash
python -m skill_memory --method er --memory 200 --seeds 0 1 2
python -m skill_memory --retention total --memory 200 --seeds 0 1 2
python -m skill_memory.report results --out comparison
```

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

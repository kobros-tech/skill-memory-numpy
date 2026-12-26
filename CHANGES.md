# 0.3.1

- A push now runs the comparison on CIFAR-100, not digits, and checks the
  dataset size. The pull_request trigger is removed to avoid duplicate runs.

# 0.3.0

- Memory is always bounded. `total` is the default; `per_chunk` is removed, so
  0.1.4's unbounded behaviour can no longer be reproduced.
- Skill Memory stores raw samples and re-augments them, as ER does.
- ER uses lr 0.05987 on split_cifar100 (ocl_survey best_configs); 0.1 elsewhere.
- Forgetting follows Avalanche's StreamForgetting. Do not compare with 0.2 numbers.
- Added `--split val`, `--lr`, `--epochs`, `--er-lr`, `--er-passes`; results.csv
  records lr, epochs and split; summary.md shows standard deviations.
- Tests updated for these changes (the report test's expected forgetting changed
  from 0.125 to 0.25 with the new definition).

## Still open

- Skills do not affect predictions. "Skill Memory" scores are those of a
  classifier retrained from the sample memory. Changing that is a new method.
- Classifier training is far shorter than ER's by default (about 600 final
  updates against 14,250 on CIFAR-100). Tune `--epochs` on validation data.
- No real CIFAR-100 results exist yet.

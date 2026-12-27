# 0.4.2: CIFAR-100 result and second review

- CI method `original` renamed to `per_chunk_no_skills`; step limit 350 minutes.
- README no longer calls `total` the default.
- CIFAR-100 (v0.4.1, 5 seeds, artifact code `f984bba`): accuracy / forgetting
  33.1% / 11.1% keeping all 47,500 samples, ER 28.4% / 37.7% keeping 2,000.
  Close to the survey's 32.3% / 11.4% and 28.3% / 37.5%. This replaces the
  "not checked: CIFAR-100" notes below.
- Lockstep repeated over seeds 0-4: see `audit/REVIEW_RESPONSE.md`.
- `audit/match_original.py` takes `SEED` and `PER_CLASS`, seeds Python's
  `random` too, and reports decision and classifier parity separately.

# 0.4.1: external review

- Probe accuracy is float32 as in the original, so threshold ties match.
- New: `reuse_is_mutable`; `max_safety_candidates=None` checks every skill.
- Details, test results and one non-matching run: `audit/REVIEW_RESPONSE.md`.

# 0.4.0: matches skill-memory 0.1.4 + ocl_survey again

Changed back to the original behaviour:

- Default Skill Memory retention is `per_chunk`, with images augmented once when
  stored. `--retention total` is still available.
- Forgetting is the notebook's definition (best so far minus current).
- ER uses lr 0.1, masks classes not seen yet, and skips a short last chunk,
  as Avalanche did in the notebook runs.
- MNIST pixels are no longer rounded after resizing.
- CI compares `er` with `original` by default.

Checked on real Split MNIST:

- Lockstep (`audit/match_original.py`, survey SlimResNet18, 80 train and 100
  test images per class, same chunks, initial weights and shuffle orders,
  float64): 0 of 3000 predictions differ, classifier weights within 3e-10,
  same retained memory and skills.
- Independent runs (`audit/compare_mnist.py`, MLP, 399 train images per class,
  8 seeds), accuracy / forgetting:
  Skill Memory original 89.6% / 4.2%, this package 90.0% / 4.0%;
  ER original 86.9% / 8.8%, this package 87.2% / 8.6%.

Not checked: CIFAR-100 (no copy of the data was available).

Things to know:

- `original` is not an equal-memory comparison: Skill Memory keeps every sample.
- 0.1.4 crashes when a task's size is a multiple of the chunk size, because
  Avalanche 0.6.0 then marks no chunk as last. This package is not affected.
- REVIEW.md's claim that ER clearly wins at equal memory came from 3 epochs on
  digits, which trains the Skill Memory classifier far less than ER. Disregard it.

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

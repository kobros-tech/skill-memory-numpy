# Changes

## Unreleased

- Added optional tracing (`learner.trace`), diagnostic artifacts and
  `--score-floor`. Learning is unchanged.
- The compare workflow also runs a one-seed skill diagnostic (`diagnose`).
- The skill probe no longer runs models whose output cannot change the decision.
  Decisions, skill states, random streams and predictions are unchanged. Errors
  such as non-finite output in a skipped evaluation are no longer raised there.
- Added `scripts/measure_skills.py` for timings and result fingerprints.

## 0.5.0

A standalone release with an explicit strategy/model interface. It breaks
compatibility with 0.4.

### Migration

| 0.4                                        | 0.5                                              |
| ------------------------------------------ | ------------------------------------------------ |
| `lr=`, `skill_lr=` on learners             | `lr=` on the model; `skill_model_factory`        |
| model `state()`, `load_state()`            | `get_state()`, `set_state()`                     |
| model `train_step(x, y, lr)`, `.active`    | `learn(x, y, classes=...)`                       |
| `nn.Model` base class                      | `nn.SGDModel`; the interface is `Model`          |
| `predict(normalised_x)`                    | `predict(raw_x)` with `preprocess=`              |
| default `retention="per_chunk"`            | default `"total"`                                |
| CLI `--er-lr`, `--er-passes`               | `--lr`, `--epochs`                               |
| CLI classifier lr 0.0599                   | `--lr` default 0.1                               |

### Behavior

- `per_chunk` stores raw samples and augments at use, like the other modes.
- ER learns short chunks and stores them; it used to discard them.
- `predict` returns only classes seen so far, and raises before any learning.
- The classifier no longer depends on how often `predict` was called.
- `learn_chunk` changes nothing if it raises.
- A `total` budget that is too small no longer corrupts the memory.
- NaN or infinite inputs and model outputs are rejected.
- `stats()` no longer emits a warning.
- The report counts a run as complete only if every experience has a row for
  every task seen so far.

### Added

- `Model`, `Strategy`, `ModelFactory`, `check_model`, `CapacityError`.
- CIFAR-10 and CIFAR-100 batch validation, restricted unpickling, atomic
  download and extraction.
- pre-commit, ruff, mypy, test and packaging CI.

### Removed

- The PyTorch parity audit (`audit/`) and the review document `REVIEW.md`.

### Kept

- The comparison workflow, adapted to the new command line. It now runs on pushes
  to `main` only, with no manual trigger. It sets the v0.4.1 learning rates explicitly.
- The protocol, the report and the analysis notebook (`analysis` extra).

## Historical CIFAR-100 results (v0.4.1)

5 seeds, code `f984bba`. These were measured with v0.4.1 and **have not been
reproduced with 0.5.0**.

| method                | samples retained | accuracy       | forgetting     |
| --------------------- | ---------------- | -------------- | -------------- |
| `per_chunk_no_skills` | 47,500           | 33.06 ± 1.08 % | 11.11 ± 1.72 % |
| ER                    | 2,000            | 28.44 ± 2.55 % | 37.73 ± 1.86 % |

This is not an equal-memory comparison: `per_chunk` kept every training sample.
The skills were switched off, so they took no part in the 33 %.

0.5.0 runs the same two methods differently. `per_chunk` now augments at every
use instead of once when stored, and ER now learns the short last chunk of each
experience. Expect the numbers to differ.

## Earlier versions

See the git history. The audit scripts are in it up to commit `f984bba` and in
`main` before 0.5.0.

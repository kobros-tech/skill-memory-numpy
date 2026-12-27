# Changes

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

### Added

- `Model`, `Strategy`, `ModelFactory`, `check_model`, `CapacityError`.
- CIFAR-10 and CIFAR-100 batch validation, restricted unpickling, atomic
  download and extraction.
- pre-commit, ruff, mypy, test and packaging CI.

### Removed

- The PyTorch parity audit, its review documents, the experiment workflow and the
  analysis notebook, with the `analysis` extra.

## Earlier versions

See the git history.

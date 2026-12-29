# API reference

Everything listed here is importable from `skill_memory`.

## `RetrainLearner(model_factory, **settings)`

| Setting      | Default   | Meaning                             |
| ------------ | --------- | ----------------------------------- |
| `retention`  | `"total"` | `total`, `per_class` or `per_chunk` |
| `total`      | `2000`    | budget for `total`                  |
| `per_class`  | `20`      | budget for `per_class`, `per_chunk` |
| `epochs`     | `3`       | classifier training epochs          |
| `batch_size` | `10`      | classifier training batch           |
| `augment`    | `None`    | `(x, rng) -> inputs`, for training  |
| `preprocess` | `None`    | `x -> inputs`, for prediction       |
| `seed`       | `0`       | `None` for fresh randomness         |
| `warm_start` | `False`   | continue from the last classifier   |

With `warm_start=True` each training starts from the previous classifier's state,
so `epochs=1` can replace several. Every training adds to the last one: predicting
between chunks then changes later results.

`augment` requires `preprocess`. Without `augment`, `preprocess` is also used for
training.

Attributes: `memory` (`SampleMemory`) and `model` (the classifier, `None` when
out of date).

## `ERLearner(model_factory, **settings)`

Settings: `total=2000`, `epochs=3` (updates per chunk), `batch_size=10` (replayed
samples per update), `augment`, `preprocess`, `seed=0`.

## Strategy methods

| Method              | Behaviour                                       |
| ------------------- | ----------------------------------------------- |
| `learn_chunk(x, y)` | learn one batch of raw samples                  |
| `end_experience()`  | task boundary; ignored by both strategies       |
| `consolidate()`     | train the classifier if needed; no-op for ER    |
| `predict(x)`        | class ids, among classes seen so far            |
| `stats()`           | `samples_seen`, `samples_retained`              |

## Errors

| Exception       | Raised when                                        |
| --------------- | -------------------------------------------------- |
| `ValueError`    | bad settings, data, labels, shapes or model output |
| `RuntimeError`  | predicting before anything was learned             |
| `CapacityError` | `total` is too small for the classes seen          |

`CapacityError` is a subclass of `RuntimeError`.

## Models

- `MLP(n_in, num_classes, hidden=64, *, lr=0.1, rng=None)`
- `SlimResNet18(num_classes, in_channels=3, image_size=32, nf=20, *, lr=0.1, rng=None)`
  for 32, 64 or 84 pixel images.

Both have `save(path)` and `load(path)` for `.npz` files.

## Evaluation

`run_protocol(strategy, benchmark, *, seed=0, chunk_size=10, val_size=0.05,
test_limit=None, log=print, on_experience=None, split="test")` trains online and
evaluates after each task. Build the strategy with
`augment=benchmark.augment, preprocess=benchmark.normalize`.

It returns `final_accuracy`, `average_forgetting`, `history` and the strategy's
`stats()`. `average_forgetting(history)` is also public.

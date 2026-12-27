# API reference

Everything listed here is importable from `skill_memory`.

## `SkillMemoryLearner(model_factory, **settings)`

| Setting                 | Default   | Meaning                                  |
| ----------------------- | --------- | ---------------------------------------- |
| `skill_model_factory`   | `None`    | separate factory for skill models        |
| `retention`             | `"total"` | `total`, `per_class` or `per_chunk`      |
| `total`                 | `2000`    | budget for `total`                       |
| `per_class`             | `20`      | budget for `per_class` and `per_chunk`   |
| `use_skills`            | `True`    | keep skills; no effect on predictions    |
| `max_skills`            | `200`     | skill store capacity                     |
| `skill_epochs`          | `1`       | passes over a chunk when training skills |
| `reuse_is_mutable`      | `True`    | train a skill when it is reused          |
| `forgetting_margin`     | `0.05`    | required old accuracy above chance (0)   |
| `score_floor`           | `0.9`     | minimum new-class score, or `None`       |
| `probe_size`            | `320`     | samples per probe                        |
| `max_safety_candidates` | `5`       | skills checked on old data, `None` = all |
| `epochs`, `batch_size`  | `3`, `10` | classifier training                      |
| `augment`               | `None`    | `(x, rng) -> inputs`, for training       |
| `preprocess`            | `None`    | `x -> inputs`, for prediction            |
| `seed`                  | `0`       | `None` for fresh randomness              |

`augment` requires `preprocess`. Without `augment`, `preprocess` is also used for
training.

Attributes: `skills` (`SkillMemory`), `memory` (`SampleMemory`), `decisions`
(list of `(class_id, "reuse" or "scratch", skill)`), `model` (the classifier,
`None` when out of date).

To retrieve a skill:

```python
skill = learner.skills.class_to_skill[class_id]
model = factory(np.random.default_rng(0))
model.set_state(learner.skills.get(skill))
```

## `ERLearner(model_factory, **settings)`

Settings: `total=2000`, `epochs=3` (updates per chunk), `batch_size=10` (replayed
samples per update), `augment`, `preprocess`, `seed=0`.

## Strategy methods

| Method              | Behaviour                                       |
| ------------------- | ----------------------------------------------- |
| `learn_chunk(x, y)` | learn one batch of raw samples                  |
| `end_experience()`  | task boundary; ignored by ER                    |
| `consolidate()`     | train the classifier if needed; no-op for ER    |
| `predict(x)`        | class ids, among classes seen so far            |
| `stats()`           | `samples_seen`, `samples_retained`, `skills`    |

## Errors

| Exception       | Raised when                                        |
| --------------- | -------------------------------------------------- |
| `ValueError`    | bad settings, data, labels, shapes or model output |
| `RuntimeError`  | predicting before anything was learned             |
| `CapacityError` | `max_skills` or `total` is too small               |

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

# Model interface

`skill_memory.Model` is a structural protocol. Implement these members; do not
inherit from anything.

| Member                          | Requirement                                    |
| ------------------------------- | ---------------------------------------------- |
| `num_classes`                   | positive `int`; labels are `0..num_classes-1`  |
| `learn(x, y, *, classes=None)`  | update on one batch; return value ignored      |
| `logits(x)`                     | `(len(x), num_classes)`, finite, deterministic |
| `get_state()`                   | `dict` of NumPy arrays                         |
| `set_state(state)`              | restore that state                             |

## Rules

- **Factory.** A strategy receives `factory(rng) -> model`, not a model. Take all
  randomness from `rng`. Each call returns a new, untrained model.
- **Inputs.** `x` is whatever your `augment` or `preprocess` returns. With
  neither, it is exactly what you passed to the strategy. The strategy does not
  change its dtype or shape.
- **Learning settings.** Learning rate, optimizer and loss belong to the model.
  Skills and the classifier can use different settings:

  ```python
  SkillMemoryLearner(
      lambda rng: MLP(64, 4, lr=0.05, rng=rng),
      skill_model_factory=lambda rng: MLP(64, 4, lr=0.1, rng=rng),
  )
  ```

- **Scores.** `softmax(logits)` is read as class probabilities. A probabilistic
  model can return log-probabilities. A model with no score for a class returns a
  large negative finite number, not `-inf`.
- **`classes`.** `ERLearner` passes the ids of the classes seen so far.
  `SkillMemoryLearner` passes nothing. You may ignore it.
- **State.** `get_state` must cover everything `learn` changes, including
  optimizer state and running statistics. `set_state` must copy, not alias, the
  arrays it receives.
- **Batching.** `logits` may be called with a whole test set. Split it inside the
  model if memory matters.

## Checking a model

```python
from skill_memory import check_model

check_model(factory, x_sample, y_sample)
```

Pass inputs in the form the model receives. The check covers the members, output
shape, determinism, seeding, and state round trips. It is a smoke test: it cannot
find every violation.

The strategies also check `logits` shape and finiteness each time they call it.

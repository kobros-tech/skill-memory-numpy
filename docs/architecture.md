# Architecture

```text
            raw (x, y)
                |
                v
+-------------------------------+        +---------------------------+
| Strategy                      |        | Model                     |
| RetrainLearner, ERLearner     |        | yours, MLP, SlimResNet18  |
|                               | learn  |                           |
| sample memory                 |------->| parameters                |
| when to retrain               | logits | the learning rule         |
|                               |<------>| prediction                |
| what to train on              | state  | state save and restore    |
+-------------------------------+        +---------------------------+
```

The two sides meet only in `skill_memory/interface.py`. Strategy modules never
import `nn.py`; a test enforces this.

## Modules

| Module         | Contents                                                |
| -------------- | ------------------------------------------------------- |
| `interface.py` | `Model` and `Strategy` protocols, `check_model`         |
| `learner.py`   | `RetrainLearner`, `ERLearner`                           |
| `memory.py`    | `SampleMemory` (raw samples)                            |
| `nn.py`        | NumPy layers, `SGDModel`, `MLP`, `SlimResNet18`         |
| `protocol.py`  | class-incremental evaluation and forgetting             |
| `data.py`      | split benchmarks                                        |
| `report.py`    | CSV summaries for command-line runs                     |

## Retraining

`RetrainLearner` only stores samples while it learns. `consolidate()`, called by
`predict` when the memory has changed, trains a new model on the whole memory. Its
cost grows with the memory size. With `warm_start` the new model begins from the
previous one's state.

## Memory

| `retention`       | What is kept                                  | Bounded |
| ----------------- | --------------------------------------------- | ------- |
| `total` (default) | `total` samples, split over seen classes      | yes     |
| `per_class`       | `per_class` samples for each class            | yes     |
| `per_chunk`       | `per_class` samples per class from each chunk | **no**  |

Samples are stored raw and augmented each time they are used.

## Guarantees

- **All or nothing:** if `learn_chunk` raises, the strategy is unchanged.
- **Reproducible:** the same seed, data, order and NumPy build give the same
  result, provided the model factory takes its randomness from the generator it
  is given. Different BLAS libraries may differ in the last bits.
- **Prediction is read-only in effect** (not with `warm_start`): `RetrainLearner` trains its
  classifier on demand, and the result does not depend on how often you predict.

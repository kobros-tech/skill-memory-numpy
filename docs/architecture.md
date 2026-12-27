# Architecture

```text
            raw (x, y)
                |
                v
+-------------------------------+        +---------------------------+
| Strategy                      |        | Model                     |
| SkillMemoryLearner, ERLearner |        | yours, MLP, SlimResNet18  |
|                               | learn  |                           |
| sample memory                 |------->| parameters                |
| skill store and decisions     | logits | the learning rule         |
| task boundaries               |<------>| prediction                |
| when to train, on what        | state  | state save and restore    |
+-------------------------------+        +---------------------------+
```

The two sides meet only in `skill_memory/interface.py`. Strategy modules never
import `nn.py`; a test enforces this.

## Modules

| Module         | Contents                                                |
| -------------- | ------------------------------------------------------- |
| `interface.py` | `Model` and `Strategy` protocols, `check_model`         |
| `learner.py`   | `SkillMemoryLearner`, `ERLearner`                       |
| `memory.py`    | `SampleMemory` (raw samples), `SkillMemory` (states)    |
| `decision.py`  | the REUSE-or-SCRATCH rule                               |
| `nn.py`        | NumPy layers, `SGDModel`, `MLP`, `SlimResNet18`         |
| `protocol.py`  | class-incremental evaluation and forgetting             |
| `data.py`      | split benchmarks                                        |
| `report.py`    | CSV summaries for command-line runs                     |

## Skill lifecycle

For each class in a chunk:

1. A class that already has a skill keeps it.
2. Otherwise every skill is scored on the new samples. The best
   `max_safety_candidates` are then checked on their old classes, using the
   sample memory. Only skills whose classes all belong to finished tasks qualify.
   Models are not run where the outcome cannot matter: nothing is scored while
   no skill qualifies, and old classes are checked only if some shortlisted
   skill passes the new-class tests.
3. The result is **reuse** of one skill, or **scratch** from the initial state.
4. The chosen state is trained on the new class (`skill_epochs`) and stored. With
   `reuse_is_mutable=False` a reused skill is assigned but not trained.

`end_experience()` marks the task boundary that makes classes eligible in step 2.
Skills are never evicted: when `max_skills` is full, `CapacityError` is raised.

Each skill is trained on one class at a time. With a softmax network this gives
states that tend to answer their own class for any input, which is one reason
they are not used for prediction.

It also limits REUSE: a new class needs a skill that never trained on it to pass
the new-class tests. With the bundled gradient models and the default
`score_floor=0.9`, expect SCRATCH for new classes. In `decisions`, later chunks
of a known class are logged as `reuse` too, so count each class's first entry to
measure reuse between classes.

## Memory

| `retention`       | What is kept                                  | Bounded |
| ----------------- | --------------------------------------------- | ------- |
| `total` (default) | `total` samples, split over seen classes      | yes     |
| `per_class`       | `per_class` samples for each class            | yes     |
| `per_chunk`       | `per_class` samples per class from each chunk | **no**  |

Samples are stored raw and augmented each time they are used.

The skill store holds one full model state per skill. For `SlimResNet18` this is
several megabytes each, so size `max_skills` accordingly.

## Guarantees

- **All or nothing:** if `learn_chunk` raises, the strategy is unchanged.
- **Reproducible:** the same seed, data, order and NumPy build give the same
  result, provided the model factory takes its randomness from the generator it
  is given. Different BLAS libraries may differ in the last bits.
- **Prediction is read-only in effect:** `SkillMemoryLearner` trains its
  classifier on demand, and the result does not depend on how often you predict.

# Response to the external port review

Reference: commit `b79fceb`, the one `ocl_survey` pins and that produced the
published numbers. The review compared package 0.3.1 with `skill-memory` main
(`46542ae`, three days newer).

## Each point

| review point | finding | action |
|---|---|---|
| `chance=0.0` is wrong, restore `1/width` | **Not correct.** Both `b79fceb` and main use `1/width` only for Avalanche `IncrementalClassifier`; for the survey's full head and for a plain MLP they return 0.0 (run and checked) | unchanged, documented in the code |
| Safety candidates should be unlimited | 5 is what `b79fceb` and the survey use. Unlimited is main's default | default 5; `None` now checks all |
| Mutable and immutable reuse | Only mutable existed | added `reuse_is_mutable` (default True) |
| Old classes probed from memory, not experiences | Correct. With default `per_chunk` the memory holds every sample, but augmented once | documented; affects skill decisions only |
| Memory policy changed | Correct for 0.3.1 | 0.4.0 restored `per_chunk` as default |
| Splits differ from Avalanche | Correct | lockstep tests feed identical chunks |
| Skills not used in prediction is a new difference | **Not correct.** `b79fceb` sets `eval_routing="none"` and predicts with the separate evaluator | unchanged |

Found while testing this review: the original computes probe accuracy in
float32, so a value exactly on a threshold (16/320 = 0.05) passed there and
failed here. Fixed.

## Equivalence results

**Decisions** (`match_decisions.py`, random skills, several classes per skill,
float64): 3000 cases, each with a cap of 5 and with no cap. Probe values and
decisions identical; REUSE chosen in 907; the cap changed the choice in 87.
(`b79fceb` has no `None`, so a cap of 1000 stands in for it.)

**Split MNIST lockstep** (`match_original.py`, SlimResNet18, 80 train and 100
test images per class, same chunks, initial weights and shuffles, float64):

- Run 1: 0 of 3000 predictions differ; classifier weights within 3e-10.
- Run 2: all 157 REUSE/SCRATCH decisions and all skills identical after every
  experience; classifiers 1-4 match to 2e-11. **Classifier 5 does not:** 91 of
  1000 predictions differ (accuracy 86.4% here, 83.7% original).

Run 2's difference starts at training step 130 of 228, where one unit sits
within 2e-8 of zero and the two sides land on opposite sides of the ReLU.
Control: PyTorch retrained with its own start nudged by 1e-12 differs from its
recorded run on 130-161 of 1000 predictions (accuracy 90.6-92.9%). So this
training run is that sensitive by itself. Exact agreement between two runs
cannot be expected; compare over several seeds.

The two recordings also differ from each other (90.2% and 83.7%), presumably
because the chunk shuffle is not fully seeded.

**Independent runs** (`compare_mnist.py`, MLP, 8 seeds): see `CHANGES.md`.

**Five seeds** (`SEED=0..4 PER_CLASS=40`, half the training data of the runs
above):

| seed | decisions | identical | skill weight gap | differing predictions | classifier weight gap |
|---|---|---|---|---|---|
| 0 | 79 | yes | 1.4e-13 | 0 / 3000 | 3.7e-10 |
| 1 | 79 | yes | 9.5e-14 | 0 / 3000 | 2.1e-10 |
| 2 | 80 | yes | 2.7e-13 | 0 / 3000 | 1.3e-09 |
| 3 | 80 | yes | 1.5e-13 | 0 / 3000 | 8.9e-12 |
| 4 | 80 | yes | 3.7e-13 | 0 / 3000 | 3.7e-11 |

These do not undo run 2 above: longer training gives a ReLU tie more chances.

## Not ported

Avalanche integration, evaluation routing (`probe`, `oracle`, `class_oracle`),
`force_decision`, reverse-engineering and timing diagnostics, fingerprint
routing, `IncrementalClassifier` skills. None is active in the survey's runs.

## Migrating

| original | this package |
|---|---|
| `SkillMemoryStrategy` | `SkillMemoryLearner` |
| `strategy.train(stream)` | `learn_chunk(x, y)`, `end_experience()` |
| `strategy.eval(stream)` | `predict(x)`, or `run_protocol` |
| `eval_memory_per_class` | `per_class` |
| `eval_learning_rate`, `eval_epochs` | `lr`, `epochs` |
| `class_train_epochs`, optimizer lr | `skill_epochs`, `skill_lr` |
| `max_safety_candidates`, `reuse_is_mutable` | same names |

## Limits

- CIFAR-100 has no lockstep test. The 5-seed CI run of this package is close to
  the survey's published numbers (see `CHANGES.md`), which is not a proof of
  step-by-step equality.
- Main's other changes since `b79fceb` (its evaluator, plugin and probing code)
  were not ported or tested.
- Matching the original does not make `per_chunk` a fair comparison with ER.

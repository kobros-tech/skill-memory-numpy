# Review of Skill Memory 0.1.4 and this refactor

## Verdict

The CIFAR-100 table (Skill Memory 32.3% accuracy / 11.4% forgetting, ER 28.3% /
37.5%, 5 seeds) **should not be reported as a Skill Memory result**. It is not a
comparison at equal memory, and the skills take no part in the predictions.

Audited: the uploaded package (same source as the pinned commit `b79fceba`) with
Avalanche 0.6.0, fed with the same online splitting as `experiments/main.py`.
The audit used 8x8 digits, not CIFAR-100. Reproduce with `audit/audit_old.py`.

## 1. The memory is the whole training stream (critical)

`experiments/main.py` feeds mini-batches of 10. `EvaluationMemoryPlugin.
after_training_exp` runs after **every** mini-batch and keeps up to 20 samples
per class from each one. A mini-batch never has more than 10, so everything is
kept.

| audit run (digits, seed 0) | seen | retained | accuracy | forgetting |
|---|---|---|---|---|
| as shipped | 1400 | **1400** | 91.4% | 1.0% |
| real 20-per-class cap | 1400 | 200 | 76.1% | 2.2% |

On CIFAR-100 this means about 47,500 retained samples against ER's 2,000. The
"evaluator" is then joint training from scratch on all data seen, which explains
the low forgetting. (The CIFAR figure follows from the code; I did not rerun it.)

**Check it on your machine:** in the old run's console output, the last line
`trained standalone evaluator on N retained samples` should show N near 47,500.

## 2. The skills do not affect any prediction (critical)

`strategy.py` hard-codes `eval_routing="none"` and `MLEvaluationPlugin` replaces
the model output with a second model trained from the sample memory. Overwriting
every skill and the main model with random noise before each evaluation gave the
same accuracy and forgetting (91.36% / 1.03%). In this package,
`use_skills=False` gives bit-identical classifiers (tested).

## 3. Why removing the evaluator gave terrible results

Each skill is trained with cross-entropy on **one class only**. The cheapest
solution is to always answer that class. The audit shows it: each inspected
skill predicted its own class for all 397 test images. Such skills carry no
information about the input, so no routing rule over their outputs can work.

A side effect: a new class almost never fits an existing skill, so REUSE does not
fire for new classes (digits: 10 classes, 10 skills). `max_skills=200` would
therefore fail on 1000-class ImageNet.

## Do two models make sense?

Not in the current form. All performance comes from the classifier; the skills
are cost without effect. For a reliable product today, ship **one model**
(`use_skills=False`) and describe it as rehearsal with retraining from scratch
(the GDumb family).

Keep skills only as a research track, and only if they can change predictions:

- train each skill with negatives (replay samples, or a one-vs-rest head), or
- freeze a shared feature extractor and keep per-class prototypes, or
- give skills groups of classes (one per experience) so each learns a real
  decision, then solve task inference separately.

Success test: removing the skills must make results worse.

## 4. Other issues

- **Unequal tuning.** The notebook does not load `best_configs`, so ER ran with
  lr 0.1 while the Skill Memory classifier used ER's tuned lr 0.0599.
- **Unequal training.** ER learns online. The classifier retrains for 3 epochs
  over all retained data after each experience. Report compute as well.
- **Extra data access.** The old safety probe read complete past experiences,
  outside any budget. This affected only skill decisions.
- **Old-class check is weak.** With a full 100-way head `chance` is 0, so
  "safe" means only old accuracy > 5%.
- **Frozen augmentation.** Retained samples are augmented once and reused. ER
  re-augments on every replay.
- **AAA and WC-Acc are empty** in the CSV: the validation stream is never
  evaluated (`eval_every=-1`).
- **Stale docs.** The config points to `src/strategies/skill_memory.py`, which
  does not exist; the validation document describes CLONE thresholds.

## Leakage

I found **no test-label or test-input leakage**: training and skill decisions use
the training stream only, and test data is used only for scoring. The package has
a test that replaces the test images and gets identical weights. The problem is
the memory budget, not test leakage. Task boundaries are used
(`use_task_boundaries: true`), as for the other methods in that config.

## What the refactor keeps and changes

Kept: per-class REUSE/SCRATCH rule, one-class skill training, probe thresholds,
classifier retrained from a fresh init, per-mini-batch retention (default),
learning rates, epochs, batch size, forgetting definition.

Changed:

- Old-class probes read the sample memory, not complete past experiences.
- ER is a new NumPy implementation, not Avalanche's `ReplayPlugin`.
- Classifier is trained only when the memory has changed.
- Random streams differ; skills and classifier now use separate ones.
- No Avalanche features: task-incremental heads, oracle/probe routing,
  reverse-engineering diagnostics and the old evaluator metrics are gone.

## How the port was checked

- SlimResNet18 against PyTorch with copied weights, 5 SGD steps: loss equal to
  within 3e-14 in float64. In float32 the gap reaches 8e-3; PyTorch float32
  against its own float64 reaches 6e-2.
- REUSE rule: identical to the original on 100,000 random inputs.
- Default digits run: 91.7% over 10 seeds; old code 91.8% over 5 seeds.
- Capped mode is **not** an exact match: old code 75.9% (5 seeds), new
  `per_class` 67.9 +/- 6.8% (10 seeds). The splits differ and 200 samples give
  only 60 training steps. On 30 identical memories the two classifiers scored
  67.1% (torch) and 64.9% (NumPy), within the spread of about 6-7.
- CIFAR-100, CIFAR-10, MNIST and TinyImageNet loaders were checked with small
  fake files, **not the real datasets**. No CIFAR-100 results exist yet for this
  package.

## Digits results from this package (10 seeds, toy problem)

| method | retained | accuracy | forgetting |
|---|---|---|---|
| Skill Memory, `per_chunk` (default) | 1330 | 91.7 +/- 0.5 | 4.0 |
| same, `use_skills=False` | 1330 | 91.7 +/- 0.5 | 4.0 |
| Skill Memory, `per_class=20` | 200 | 67.9 +/- 6.8 | 13.7 |
| Skill Memory, `total=200` | 200 | 65.0 +/- 5.1 | 17.8 |
| ER, `total=200` | 200 | **86.4 +/- 3.3** | 10.4 |

At equal memory ER wins clearly here. I expect the same or a wider gap on
CIFAR-100, but that is a prediction until you run it.

## Suggested order of fixes

1. Run CIFAR-100 with `--retention total --memory 2000` against `--method er
   --memory 2000`, 5 seeds.
2. Make `total` the default and delete `per_chunk`.
3. Tune both methods on the validation split (`Benchmark.experiences` holds it
   out; a validation evaluation still has to be added).
4. Decide on skills using the success test above; otherwise delete them.

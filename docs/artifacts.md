# Comparison artifacts

`python -m skill_memory` writes `run_*.csv` (results) and `trace_*.json`
(diagnostics) after every experience. `python -m skill_memory.report` merges them:

| File | Contents |
| --- | --- |
| `summary.md` | results table, decisions, rejection reasons, times |
| `summary.csv`, `results.csv` | unchanged from before |
| `decision_trace.csv` | one row per candidate of each new-class decision |
| `computation_trace.csv` | one row per run and operation |
| `skill_contribution.csv` | per-run counts, long format |
| `prediction_comparison.csv` | outcomes, long format |
| `configuration.json`, `environment.json` | one entry per run |

Every CSV starts with `benchmark`, `method`, `seed`. An empty cell means not
measured or not applicable. Tracing reads values the run computes anyway: it
never runs a model or draws random numbers.

## `decision_trace.csv`

Only the first decision for a class is recorded. A decision with no candidate has
one row with empty candidate columns.

| Column | Meaning |
| --- | --- |
| `task` | 0-based, as in `results.csv` |
| `class_id` | the new class |
| `classes_seen`, `skills_after`, `skill_bytes_after` | classes with a skill, stored skills and their array bytes after this decision |
| `decision`, `selected_skill` | `reuse` or `scratch`; the skill reused |
| `rejection_reason` | why scratch (below); empty for reuse |
| `eligible_count`, `eligible_skills` | skills of finished tasks only |
| `candidates_evaluated` | skills scored on the new class |
| `score_floor` | minimum new-class score; empty means `chance` |
| `candidate_skill`, `rank` | skill id; 1-based place by new-class result |
| `new_score`, `new_accuracy` | geometric mean probability; top-1 accuracy |
| `chance` | chance level used by the rule |
| `passed_new_class_test` | both new-class values are high enough |
| `safety_evaluated`, `old_accuracy` | old classes checked; the lowest accuracy |
| `passed_safety` | empty when not evaluated |
| `status` | `ineligible`, `outside_candidate_limit`, `failed_new_class_test`, `failed_old_class_safety`, `rejected_by_ranking` or `selected` |

Rejection reasons: `no_skills`, `no_eligible_skills`,
`no_candidate_passed_new_class_test`, `failed_old_class_safety`,
`rejected_by_ranking` (safe and passing, but not ahead of the largest gap) and
`candidate_limit` (only skills outside `max_safety_candidates` passed).

No candidates are scored when no skill is eligible. Old classes are checked only
when a shortlisted skill passes the new-class test.

## `computation_trace.csv`

`operation`, `calls`, `samples`, `seconds` (wall clock). Rows overlap:

- `skill_subsystem` is the whole skill step and contains the six skill rows.
- `skill_probe` contains `new_class_scoring`, `old_class_safety`, the probe's
  state copies, and the random draws and augmentation of probe inputs.
- `new_class_scoring` and `old_class_safety` time model scoring only; `calls`
  counts model evaluations.
- `skill_training` samples are chunk samples times `skill_epochs`.
- `online_training` is ER's learning. `classifier_consolidation` samples are the
  retained samples, not samples times epochs.

Work from a chunk that was rolled back stays counted. Run wall-clock time is the
`seconds` column of `results.csv`.

## `skill_contribution.csv`

`metric`, `id`, `value`. `id` is a skill, task or class for `classes_per_skill`,
`reuse_by_task` and `reuse_by_class`. `rejected_reuse_attempts` counts new
classes that had an eligible skill and still started from scratch. Reuse alone
does not make a skill useful.

`skill_storage_bytes` and `skill_storage_bytes_per_skill` are the stored arrays at
the end, without Python overhead or the temporary copies made while learning.
`skills_by_classes_seen` and `skill_bytes_by_classes_seen` give their growth;
`id` is the number of classes seen.

## `prediction_comparison.csv`

`experience` (1-based), `measure`, `id`, `value`, `n`. Measures: `accuracy`,
`forgetting`, `class_accuracy` (`id` is the class, `n` its test samples) and
`predictions_sha256`, a hash of all predictions after that experience. Per-task
accuracy is in `results.csv`.

## Scratch-only comparison

`--score-floor 1` disables cross-class reuse without changing the algorithm: a
new-class score is at most 1 and reuse needs more than the floor. In the
workflow this is the method `scratch_only`; `total` is the matching reuse run.
Neither is in `METHODS` by default.

Only floors 1.0 and 0.9 are paired, with the same seed, settings and commit. If
several runs qualify for one side, the pair is reported as ambiguous.

## CIFAR-100 diagnostic job

On every workflow run, `diagnose` runs `total` for seed `DIAGNOSTIC_SEED` and
uploads `diagnostics-<benchmark>-<run number>`. It is separate from the five-seed
comparison, whose tables do not include it. It may not finish within its time
limit; then the artifact covers the completed experiences only.

## Overhead

The tests show that tracing does not change results. Its runtime and memory
overhead have not been measured.

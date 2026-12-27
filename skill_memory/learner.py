# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The strategies: Skill Memory and an experience-replay (ER) baseline.

Both own their memory and learning policy, and reach models only through
``skill_memory.interface``. Inputs are raw samples everywhere: ``augment`` and
``preprocess`` turn them into model inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import numpy as np

from .decision import can_reuse, find_best_skill
from .errors import CapacityError
from .interface import Model, ModelFactory, copy_state, scores
from .memory import SampleMemory, SkillMemory, positive_int
from .trace import Trace

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]
Preprocess = Callable[[np.ndarray], np.ndarray]


class _Rehearsal:
    """Input validation, preprocessing and prediction shared by the strategies."""

    num_classes: int
    sample_shape: tuple[int, ...] | None = None
    trace: Trace | None = None  # optional diagnostics, see trace.py

    def _timed(self, operation: str, samples: int = 0):
        if self.trace is None:
            return nullcontext()
        return self.trace.time(operation, samples)

    def __init__(self, augment: Augment | None, preprocess: Preprocess | None):
        if augment is not None and preprocess is None:
            raise ValueError(
                "augment needs preprocess, which predict applies instead of augment "
                "(pass preprocess=lambda x: x if none is needed)"
            )
        self._augment = augment
        self._preprocess = preprocess
        self.seen_classes: set[int] = set()
        self.samples_seen = 0

    def _train_inputs(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._augment is not None:
            return self._augment(x, rng)
        return x if self._preprocess is None else self._preprocess(x)

    def _check_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.ndim < 1:
            raise ValueError("x must have a leading sample dimension")
        if np.issubdtype(x.dtype, np.inexact) and not np.isfinite(x).all():
            raise ValueError("x contains NaN or infinity")
        if self.sample_shape is not None and x.shape[1:] != self.sample_shape:
            raise ValueError(
                f"samples have shape {x.shape[1:]}, expected {self.sample_shape}"
            )
        return x

    def _check_batch(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._check_x(x), np.asarray(y)
        if y.ndim != 1 or len(x) == 0 or len(x) != len(y):
            raise ValueError("x and y must be non-empty and of equal length")
        if (
            not np.issubdtype(y.dtype, np.integer)
            or y.min() < 0
            or y.max() >= self.num_classes
        ):
            raise ValueError(f"labels must be integers in [0, {self.num_classes})")
        return x, y

    def _classifier(self) -> Model:
        raise NotImplementedError

    def predict(self, x) -> np.ndarray:
        """Class ids for raw inputs, chosen among the classes seen so far."""
        if not self.seen_classes:
            raise RuntimeError("nothing learned yet")
        x = self._check_x(x)
        if not len(x):
            return np.empty(0, np.int64)
        model = self._classifier()  # timed as consolidation, not evaluation
        with self._timed("classifier_evaluation", len(x)):
            inputs = x if self._preprocess is None else self._preprocess(x)
            seen = np.array(sorted(self.seen_classes))
            return seen[scores(model, inputs)[:, seen].argmax(1)]


class SkillMemoryLearner(_Rehearsal):
    """Skill Memory with a separately retrained classifier.

    Two independent parts:

    * skills: one model state per class, or per REUSE group. Each new class is
      either assigned to an existing skill or trained from the initial state.
      Skills do NOT take part in ``predict``.
    * classifier: a fresh model trained from scratch on the sample memory when a
      prediction is needed. It produces every prediction.

    ``use_skills=False`` drops the first part. Predictions are bit-identical.

    Args:
        model_factory: ``rng -> Model``, used for the classifier.
        skill_model_factory: ``rng -> Model`` for skills, if they need other
            settings (such as a learning rate). Defaults to ``model_factory``.
        retention, per_class, total: see ``SampleMemory``.
        augment: ``(x, rng) -> model inputs``, used for training.
        preprocess: ``x -> model inputs``, used for prediction. Required with
            ``augment``; used for training too when there is no ``augment``.
    """

    def __init__(
        self,
        model_factory: ModelFactory,
        *,
        skill_model_factory: ModelFactory | None = None,
        retention: str = "total",
        per_class: int = 20,
        total: int = 2000,
        use_skills: bool = True,
        max_skills: int = 200,
        skill_epochs: int = 1,
        forgetting_margin: float = 0.05,
        score_floor: float | None = 0.9,
        probe_size: int = 320,
        max_safety_candidates: int | None = 5,
        reuse_is_mutable: bool = True,
        epochs: int = 3,
        batch_size: int = 10,
        augment: Augment | None = None,
        preprocess: Preprocess | None = None,
        seed: int | None = 0,
    ):
        super().__init__(augment, preprocess)
        self.epochs = positive_int("epochs", epochs)
        self.batch_size = positive_int("batch_size", batch_size)
        self.skill_epochs = positive_int("skill_epochs", skill_epochs)
        self.probe_size = positive_int("probe_size", probe_size)
        if max_safety_candidates is not None:
            positive_int("max_safety_candidates", max_safety_candidates)
        if not 0 <= forgetting_margin <= 1:
            raise ValueError("forgetting_margin must be in [0, 1]")
        if score_floor is not None and not 0 <= score_floor <= 1:
            raise ValueError("score_floor must be in [0, 1] or None")
        self.max_candidates = max_safety_candidates
        self.margin, self.floor = forgetting_margin, score_floor
        self.mutable = reuse_is_mutable
        self.use_skills = use_skills
        self.model_factory = model_factory

        # Separate random streams: skill work can never change the classifier.
        skill, fit, init = np.random.SeedSequence(seed).spawn(3)
        self.skill_rng = np.random.default_rng(skill)
        self._fit_seed = int(np.random.default_rng(fit).integers(2**63))
        init_seed = int(np.random.default_rng(init).integers(2**31))

        self.memory = SampleMemory(retention, per_class, total, seed)
        self.skills = SkillMemory(max_skills)
        self.completed_classes: set[int] = set()
        self.current_classes: set[int] = set()
        self.decisions: list[tuple[int, str, int]] = []
        self._probed: tuple[set[int], list[dict]] = (set(), [])  # for trace
        self.model: Model | None = None

        factory = skill_model_factory or model_factory
        self._worker = factory(np.random.default_rng(init_seed))
        self.num_classes = self._worker.num_classes
        self._initial_state = copy_state(self._worker.get_state())

    # -- training -----------------------------------------------------------

    def learn_chunk(self, x, y) -> None:
        """Consume one online mini-batch of raw samples.

        All or nothing: if this raises, the learner is left as it was.
        """
        x, y = self._check_batch(x, y)
        classes = [int(c) for c in np.unique(y)]
        self.memory.check_room(set(classes))
        saved = (
            self.memory.snapshot(),
            self.skills.snapshot(),
            self.skill_rng.bit_generator.state,
            len(self.decisions),
        )
        if self.trace is not None:
            traced = len(self.trace.decisions), self.trace.continuations
        try:
            for c in classes:
                xc = x[y == c]
                if self.use_skills:
                    with self._timed("skill_subsystem", len(xc)):
                        self._skill_step(c, xc)
                self.memory.add(xc, c)
        except BaseException:
            memory, skills, rng_state, n_decisions = saved
            self.memory.restore(memory)
            self.skills.restore(skills)
            self.skill_rng.bit_generator.state = rng_state
            del self.decisions[n_decisions:]
            if self.trace is not None:  # timings stay: that work did happen
                del self.trace.decisions[traced[0] :]
                self.trace.continuations = traced[1]
            raise
        self.sample_shape = x.shape[1:]
        self.samples_seen += len(y)
        self.seen_classes.update(classes)
        self.current_classes.update(classes)
        self.model = None

    def end_experience(self) -> None:
        """Mark a task boundary: classes seen so far become eligible for reuse."""
        self.completed_classes |= self.current_classes
        self.current_classes = set()
        if self.trace is not None:
            self.trace.task += 1

    def _train_skill(self, xc: np.ndarray, c: int) -> None:
        for _ in range(self.skill_epochs):
            order = self.skill_rng.permutation(len(xc))
            batch = self._train_inputs(xc[order], self.skill_rng)
            for i in range(0, len(batch), 64):
                part = batch[i : i + 64]
                self._worker.learn(part, np.full(len(part), c))

    def _skill_step(self, c: int, xc: np.ndarray) -> None:
        skill = self.skills.class_to_skill.get(c)
        new_class = skill is None
        checked: list[dict] = []
        if new_class:
            self._probed = (set(), [])
            with self._timed("skill_probe"):
                checked = self._probe(c, xc)
            best = find_best_skill(checked, self.margin, self.floor)
            skill = None if best is None else best["skill"]
            decision = "scratch" if best is None else "reuse"
        else:
            decision = "reuse"
        n_skills = len(self.skills)  # before this class adds one
        if skill is None and len(self.skills) >= self.skills.max_skills:
            raise CapacityError(
                f"class {c} needs a new skill but all {self.skills.max_skills} are used"
            )
        if skill is not None and not self.mutable:  # keep the snapshot as it is
            self.skills.assign(skill, c)
        else:
            with self._timed("skill_state_copy"):
                self._worker.set_state(
                    copy_state(self._initial_state)
                    if skill is None
                    else self.skills.get(skill)
                )
            with self._timed("skill_training", len(xc) * self.skill_epochs):
                self._train_skill(xc, c)
            with self._timed("skill_state_copy"):
                state = self._worker.get_state()
            with self._timed("skill_state_store"):
                if skill is None:
                    skill = self.skills.add(state, c)
                else:
                    self.skills.assign(skill, c)
                    self.skills.update(skill, state)
        self.decisions.append((c, decision, skill))
        if self.trace is None:
            return
        if not new_class:
            self.trace.continuations += 1
            return
        eligible, scored = self._probed
        self.trace.decision(
            c,
            decision,
            skill,
            n_skills=n_skills,
            classes_seen=len(self.skills.class_to_skill),
            skills_after=len(self.skills),
            skill_bytes_after=self.skills.nbytes(),
            eligible=eligible,
            scored=scored,
            checked=checked,
            max_candidates=self.max_candidates,
            score_floor=self.floor,
            margin=self.margin,
        )

    def _score(self, x: np.ndarray, c: int) -> tuple[float, float]:
        """Geometric mean probability of class ``c``, and top-1 accuracy."""
        logits = scores(self._worker, x)
        z = logits - logits.max(1, keepdims=True)
        logp = z[:, c] - np.log(np.exp(z).sum(1))
        accuracy = np.float32((logits.argmax(1) == c).sum()) / np.float32(len(x))
        return float(np.exp(logp.mean())), float(accuracy)

    def _probe(self, c: int, xc: np.ndarray) -> list[dict]:
        """New-class fit for every skill, then old-class safety for the best few.

        Returns nothing when no skill can be reused, whatever its old-class
        accuracy would be; models are then not run where the result cannot
        matter. Random numbers are still drawn as in a full probe, so later
        training is unaffected.

        ``chance`` is 0 because models score all ``num_classes`` outputs.
        """
        if not len(self.skills):
            return []
        new_x = self._train_inputs(xc[: self.probe_size], self.skill_rng)
        eligible = {
            skill
            for skill, classes in enumerate(self.skills.classes)
            if classes <= self.completed_classes
        }
        self._probed = (eligible, [])
        if not eligible:  # e.g. the whole first experience
            return []
        candidates: list[dict[str, Any]] = []
        for skill in range(len(self.skills)):
            with self._timed("skill_state_copy"):
                self._worker.set_state(self.skills.get(skill))
            with self._timed("new_class_scoring", len(new_x)):
                score, accuracy = self._score(new_x, c)
            candidates.append(
                {
                    "skill": skill,
                    "new_score": score,
                    "new_accuracy": accuracy,
                    "chance": 0.0,
                }
            )
        candidates.sort(key=lambda r: (r["new_score"], r["new_accuracy"]), reverse=True)
        self._probed = (eligible, candidates)
        shortlist = [
            r
            for r in candidates[: self.max_candidates]  # None checks every skill
            if r["skill"] in eligible
        ]
        # find_best_skill can only pick a skill that passes these two tests.
        can_win = any(can_reuse(r, self.floor) for r in shortlist)
        results = []
        for r in shortlist:
            old = sorted(self.skills.classes[r["skill"]])
            if can_win:
                with self._timed("skill_state_copy"):
                    self._worker.set_state(self.skills.get(r["skill"]))
            accuracies = []
            for o in old:  # old data comes from the sample memory only
                stored = self.memory.items[o]
                pick = self.skill_rng.permutation(len(stored))[: self.probe_size]
                old_x = np.stack([stored[i] for i in pick])
                inputs = self._train_inputs(old_x, self.skill_rng)  # draws always
                if can_win:
                    with self._timed("old_class_safety", len(inputs)):
                        accuracies.append(self._score(inputs, o)[1])
            if can_win:
                results.append({**r, "old_accuracy": min(accuracies)})
        return results

    # -- inference ----------------------------------------------------------

    def consolidate(self) -> SkillMemoryLearner:
        """Train a fresh classifier on the sample memory, if it has changed.

        The result depends only on the seed, the memory and ``samples_seen``,
        not on how often ``predict`` was called earlier.
        """
        if not self.seen_classes:
            raise RuntimeError("nothing learned yet")
        if self.model is not None:
            return self
        rng = np.random.default_rng([self._fit_seed, self.samples_seen])
        x, y = self.memory.arrays()
        model = self.model_factory(rng)
        if model.num_classes != self.num_classes:
            raise ValueError("classifier and skill models disagree on num_classes")
        with self._timed("classifier_consolidation", len(y)):
            for _ in range(self.epochs):
                order = rng.permutation(len(y))
                for i in range(0, len(y), self.batch_size):
                    pick = order[i : i + self.batch_size]
                    model.learn(self._train_inputs(x[pick], rng), y[pick])
        self.model = model
        return self

    def _classifier(self) -> Model:
        self.consolidate()
        assert self.model is not None
        return self.model

    def stats(self) -> dict[str, int]:
        return {
            "samples_seen": self.samples_seen,
            "samples_retained": len(self.memory),
            "skills": len(self.skills),
        }


class ERLearner(_Rehearsal):
    """Experience replay with a class-balanced buffer (baseline).

    Each chunk is learned together with ``batch_size`` replayed samples,
    ``epochs`` times. ``model`` receives the ids of the classes seen so far.
    """

    def __init__(
        self,
        model_factory: ModelFactory,
        *,
        total: int = 2000,
        epochs: int = 3,
        batch_size: int = 10,
        augment: Augment | None = None,
        preprocess: Preprocess | None = None,
        seed: int | None = 0,
    ):
        super().__init__(augment, preprocess)
        self.epochs = positive_int("epochs", epochs)
        self.batch_size = positive_int("batch_size", batch_size)
        replay, init = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(replay)
        self.model = model_factory(np.random.default_rng(init))
        self.num_classes = self.model.num_classes
        self.memory = SampleMemory("total", total=total, seed=seed)

    def learn_chunk(self, x, y) -> None:
        """Learn one mini-batch. If this raises, the learner is left as it was."""
        x, y = self._check_batch(x, y)
        classes = [int(c) for c in np.unique(y)]
        self.memory.check_room(set(classes))
        saved = (
            self.memory.snapshot(),
            self.rng.bit_generator.state,
            copy_state(self.model.get_state()),
        )
        try:
            seen = np.array(sorted(self.seen_classes.union(classes)))
            with self._timed("online_training", len(y)):
                for _ in range(self.epochs):
                    bx, by = self._train_inputs(x, self.rng), y
                    if len(self.memory):
                        rx, ry = self.memory.draw(self.rng, self.batch_size)
                        bx = np.concatenate([bx, self._train_inputs(rx, self.rng)])
                        by = np.concatenate([by, ry])
                    self.model.learn(bx, by, classes=seen)
            for c in classes:
                self.memory.add(x[y == c], c)  # raw, re-augmented at every replay
        except BaseException:
            memory, rng_state, state = saved
            self.memory.restore(memory)
            self.rng.bit_generator.state = rng_state
            self.model.set_state(state)
            raise
        self.sample_shape = x.shape[1:]
        self.samples_seen += len(y)
        self.seen_classes.update(classes)

    def end_experience(self) -> None:
        """ER does not use task boundaries."""

    def consolidate(self) -> ERLearner:
        return self

    def _classifier(self) -> Model:
        return self.model

    def stats(self) -> dict[str, int]:
        return {
            "samples_seen": self.samples_seen,
            "samples_retained": len(self.memory),
            "skills": 0,
        }

"""The two learners. Both expose learn_chunk / end_experience / consolidate / predict."""

from __future__ import annotations

import warnings

import numpy as np

from .decision import find_best_skill
from .memory import SampleMemory, SkillMemory
from .nn import DTYPE, cross_entropy


def _identity(x, rng):
    return x.astype(DTYPE)


def _streams(seed, n):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def _check(x, y, num_classes):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0 or len(x) != len(y) or y.ndim != 1:
        raise ValueError("x and y must be non-empty and of equal length")
    if not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= num_classes:
        raise ValueError(f"labels must be integers in [0, {num_classes})")
    return x, y


class SkillMemoryLearner:
    """Skill Memory with a separately retrained classifier.

    Two independent parts, exactly as in 0.1.4:

    * skills: one weight snapshot per class (or per REUSE group). Bookkeeping
      only. They do NOT take part in `predict`.
    * classifier: a fresh model trained from scratch on the sample memory each
      time it is needed. It produces every prediction.

    `use_skills=False` drops the first part. Predictions are bit-identical.
    """

    def __init__(self, model_factory, *, retention="per_chunk", per_class=20, total=2000,
                 use_skills=True, max_skills=200, skill_lr=0.1, skill_epochs=1,
                 forgetting_margin=0.05, score_floor=0.9, probe_size=320,
                 max_safety_candidates=5, reuse_is_mutable=True, lr=0.0598728574654861, epochs=3,
                 batch_size=10, augment=None, seed=0):
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if max_safety_candidates is not None and max_safety_candidates < 1:
            raise ValueError("max_safety_candidates must be positive or None")
        self.mutable = reuse_is_mutable
        self.model_factory = model_factory
        self.augment = augment or _identity
        self.use_skills = use_skills
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.skill_lr, self.skill_epochs = skill_lr, skill_epochs
        self.margin, self.floor = forgetting_margin, score_floor
        self.probe_size, self.max_candidates = probe_size, max_safety_candidates
        # Separate random streams: skill work can never change the classifier.
        self.skill_rng, self.fit_rng, init, self.memory_rng = _streams(seed, 4)
        self.init_seed = int(init.integers(2**31))
        self.memory = SampleMemory(retention, per_class, total, seed)
        # The original stores each retained image already augmented, once.
        # Bounded modes store raw images and augment at every use.
        self.frozen = retention == "per_chunk"
        self.skills = SkillMemory(max_skills)
        self.completed_classes: set[int] = set()
        self.current_classes: set[int] = set()
        self.decisions: list[tuple[int, str, int]] = []
        self.num_classes = model_factory(np.random.default_rng(0)).num_classes
        self.samples_seen = 0
        self.model = None
        if use_skills:
            self.worker = model_factory(np.random.default_rng(self.init_seed))
            self.initial_state = self.worker.state()

    # -- training -----------------------------------------------------------

    def learn_chunk(self, x, y):
        """Consume one online mini-batch of raw samples."""
        x, y = _check(x, y, self.num_classes)
        self.samples_seen += len(y)
        self.model = None
        for c in map(int, np.unique(y)):
            xc = x[y == c]
            self.current_classes.add(c)
            if self.use_skills:
                self._skill_step(c, xc)
            self.memory.add(self._frozen_copy(xc) if self.frozen else xc, c)

    def _frozen_copy(self, xc):
        return self.augment(xc, self.memory_rng)

    def _stored(self, x, rng):
        """Model inputs for samples taken from the memory."""
        return x.astype(DTYPE) if self.frozen else self.augment(x, rng)

    def end_experience(self):
        self.completed_classes |= self.current_classes
        self.current_classes = set()

    def _train_skill(self, xc, c):
        for _ in range(self.skill_epochs):
            batch = self.augment(xc[self.skill_rng.permutation(len(xc))], self.skill_rng)
            for i in range(0, len(batch), 64):
                part = batch[i:i + 64]
                self.worker.train_step(part, np.full(len(part), c), self.skill_lr)

    def _skill_step(self, c, xc):
        skill = self.skills.class_to_skill.get(c)
        if skill is None:
            best = find_best_skill(self._probe(c, xc), self.margin, self.floor)
            skill = None if best is None else best["skill"]
            decision = "scratch" if best is None else "reuse"
        else:
            decision = "reuse"
        if skill is not None and not self.mutable:  # keep the snapshot as it is
            self.skills.assign(skill, c)
            self.decisions.append((c, decision, skill))
            return
        self.worker.load_state(self.initial_state if skill is None
                               else self.skills.states[skill])
        self._train_skill(xc, c)
        if skill is None:
            skill = self.skills.add(self.worker.state(), c)
        else:
            self.skills.assign(skill, c)
            self.skills.states[skill] = self.worker.state()
        self.decisions.append((c, decision, skill))

    def _score(self, x, c):
        y = np.full(len(x), c)
        logits = self.worker.logits(x)
        # float32 like the original, so ties with a threshold resolve the same way
        accuracy = np.float32((logits.argmax(1) == y).sum()) / np.float32(len(y))
        return float(np.exp(-cross_entropy(logits, y)[0])), float(accuracy)

    def _probe(self, c, xc):
        """New-class fit for every skill, then old-class safety for the best few.

        chance is 0: the original uses 1/width only for Avalanche's
        IncrementalClassifier, and these models have a full-width head."""
        new_x = self.augment(xc[:self.probe_size], self.skill_rng)
        candidates = []
        for skill, state in enumerate(self.skills.states):
            self.worker.load_state(state)
            score, accuracy = self._score(new_x, c)
            candidates.append({"skill": skill, "new_score": score,
                               "new_accuracy": accuracy, "chance": 0.0})
        candidates.sort(key=lambda r: (r["new_score"], r["new_accuracy"]), reverse=True)
        results = []
        for r in candidates[:self.max_candidates]:  # None checks every skill
            old = sorted(self.skills.classes[r["skill"]])
            if not all(o in self.completed_classes for o in old):
                continue
            self.worker.load_state(self.skills.states[r["skill"]])
            accuracies = []
            for o in old:  # old data comes from the sample memory only
                stored = self.memory.items[o]
                pick = self.skill_rng.permutation(len(stored))[:self.probe_size]
                accuracies.append(self._score(
                    self._stored(np.stack([stored[i] for i in pick]), self.skill_rng), o)[1])
            results.append({**r, "old_accuracy": min(accuracies)})
        return results

    # -- inference ----------------------------------------------------------

    def consolidate(self):
        """Train a fresh classifier on everything in the sample memory."""
        if not len(self.memory):
            raise RuntimeError("nothing learned yet")
        x, y = self.memory.arrays()
        model = self.model_factory(self.fit_rng)  # fresh init every time, as in 0.1.4
        for _ in range(self.epochs):
            order = self.fit_rng.permutation(len(y))
            for i in range(0, len(y), self.batch_size):
                pick = order[i:i + self.batch_size]
                model.train_step(self._stored(x[pick], self.fit_rng), y[pick], self.lr)
        self.model = model
        return self

    def predict(self, x):
        """Class ids for already-normalised inputs."""
        if self.model is None:
            self.consolidate()
        return self.model.logits(np.asarray(x, DTYPE)).argmax(1)

    def stats(self):
        kept = len(self.memory)
        if (self.memory.retention == "per_chunk" and self.memory.items
                and kept > self.memory.per_class * len(self.memory.items)):
            warnings.warn(f"retention='per_chunk' holds {kept} of {self.samples_seen} "
                          "samples: not comparable with a bounded replay method", stacklevel=2)
        return {"samples_seen": self.samples_seen, "samples_retained": kept,
                "skills": len(self.skills)}


class ERLearner:
    """Experience replay with a class-balanced buffer (baseline)."""

    def __init__(self, model_factory, *, total=2000, lr=0.1, epochs=3, batch_size=10,
                 augment=None, seed=0):
        self.augment = augment or _identity
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.rng, _, init = _streams(seed, 3)  # unused stream keeps 0.2 seeds
        self.model = model_factory(init)
        self.memory = SampleMemory("total", total=total, seed=seed)
        self.seen_classes = np.zeros(self.model.num_classes, bool)
        self.samples_seen = 0

    def learn_chunk(self, x, y):
        x, y = _check(x, y, self.model.num_classes)
        self.samples_seen += len(y)
        self.seen_classes[y] = True
        if len(y) < self.batch_size:
            return  # main.py trains with drop_last=True
        self.model.active = self.seen_classes  # Avalanche's IncrementalClassifier
        buffer = self.memory.arrays() if len(self.memory) else None  # raw samples
        for _ in range(self.epochs):
            bx, by = self.augment(x, self.rng), y
            if buffer:
                pick = self.rng.integers(len(buffer[1]), size=self.batch_size)
                bx = np.concatenate([bx, self.augment(buffer[0][pick], self.rng)])
                by = np.concatenate([by, buffer[1][pick]])
            self.model.train_step(bx, by, self.lr)
        for c in map(int, np.unique(y)):
            self.memory.add(x[y == c], c)  # raw, re-augmented at every replay

    def end_experience(self):
        pass

    def consolidate(self):
        return self

    def predict(self, x):
        logits = self.model.logits(np.asarray(x, DTYPE))
        return np.where(self.seen_classes, logits, -np.inf).argmax(1)

    def stats(self):
        return {"samples_seen": self.samples_seen,
                "samples_retained": len(self.memory), "skills": 0}

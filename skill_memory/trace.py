# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Optional diagnostics: decisions, operation timings and prediction outcomes.

Set ``learner.trace = Trace()`` before learning. A trace only records values the
run computes anyway: it never runs a model and never draws random numbers.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from contextlib import contextmanager
from typing import Any

import numpy as np

from .decision import can_reuse

OPERATIONS = (
    "skill_subsystem",  # the whole skill step; contains the six below it
    "skill_probe",  # contains both scoring rows and some state copies
    "new_class_scoring",
    "old_class_safety",
    "skill_training",
    "skill_state_copy",
    "skill_state_store",
    "online_training",  # ER only
    "classifier_consolidation",
    "classifier_evaluation",
)


class Trace:
    def __init__(self) -> None:
        self.task = 0
        self.decisions: list[dict[str, Any]] = []
        self.continuations = 0  # later chunks of a class that has a skill
        self.computation = {
            op: {"calls": 0, "samples": 0, "seconds": 0.0} for op in OPERATIONS
        }
        self.outcomes: list[dict[str, Any]] = []

    @contextmanager
    def time(self, operation: str, samples: int = 0):
        start = time.perf_counter()
        try:
            yield
        finally:
            total = self.computation[operation]
            total["calls"] += 1
            total["samples"] += samples
            total["seconds"] += time.perf_counter() - start

    def decision(
        self,
        class_id: int,
        decision: str,
        skill: int,
        *,
        n_skills: int,
        classes_seen: int,
        skills_after: int,
        skill_bytes_after: int,
        eligible: set[int],
        scored: list[dict],
        checked: list[dict],
        max_candidates: int | None,
        score_floor: float | None,
        margin: float,
    ) -> None:
        """Record the first decision for a class.

        ``scored`` is every new-class result, best first; ``checked`` holds the
        results whose old classes were evaluated.
        """
        old = {r["skill"]: r["old_accuracy"] for r in checked}
        candidates = []
        for rank, r in enumerate(scored):
            s = r["skill"]
            passed = can_reuse(r, score_floor)
            safe = old[s] > r["chance"] + margin if s in old else None
            if s not in eligible:
                status = "ineligible"
            elif max_candidates is not None and rank >= max_candidates:
                status = "outside_candidate_limit"
            elif not passed:
                status = "failed_new_class_test"
            elif safe is False:
                status = "failed_old_class_safety"
            elif decision == "reuse" and s == skill:
                status = "selected"
            else:
                status = "rejected_by_ranking"
            candidates.append(
                {
                    "skill": s,
                    "rank": rank + 1,
                    "new_score": r["new_score"],
                    "new_accuracy": r["new_accuracy"],
                    "chance": r["chance"],
                    "passed_new_class_test": passed,
                    "safety_evaluated": s in old,
                    "old_accuracy": old.get(s),
                    "passed_safety": safe,
                    "status": status,
                }
            )

        statuses = {c["status"] for c in candidates}
        if decision == "reuse":
            reason = ""
        elif not n_skills:
            reason = "no_skills"
        elif not eligible:
            reason = "no_eligible_skills"
        elif "rejected_by_ranking" in statuses:
            reason = "rejected_by_ranking"
        elif "failed_old_class_safety" in statuses:
            reason = "failed_old_class_safety"
        elif any(
            c["status"] == "outside_candidate_limit" and c["passed_new_class_test"]
            for c in candidates
        ):
            reason = "candidate_limit"
        else:
            reason = "no_candidate_passed_new_class_test"
        self.decisions.append(
            {
                "task": self.task,
                "class_id": class_id,
                "classes_seen": classes_seen,
                "skills_after": skills_after,
                "skill_bytes_after": skill_bytes_after,
                "eligible_skills": sorted(eligible),
                "candidates": candidates,
                "score_floor": score_floor,
                "decision": decision,
                "selected_skill": skill if decision == "reuse" else None,
                "rejection_reason": reason,
            }
        )


class Outcome:
    """One evaluation, fed a batch at a time; no predictions are kept."""

    def __init__(self, experience: int) -> None:
        self.experience = experience
        self._hash = hashlib.sha256()
        self._total: Counter = Counter()
        self._correct: Counter = Counter()

    def add(self, predictions: np.ndarray, labels: np.ndarray) -> None:
        # same bytes as hashing all predictions at once
        self._hash.update(np.ascontiguousarray(predictions, "<i8").data)
        for counter, y in (
            (self._total, labels),
            (self._correct, labels[predictions == labels]),
        ):
            classes, counts = np.unique(y, return_counts=True)
            counter.update(dict(zip(classes.tolist(), counts.tolist())))

    def result(self) -> dict[str, Any]:
        return {
            "experience": self.experience,
            "predictions_sha256": self._hash.hexdigest(),
            "classes": [
                {"class_id": c, "accuracy": self._correct[c] / n, "n": n}
                for c, n in sorted(self._total.items())
            ],
        }

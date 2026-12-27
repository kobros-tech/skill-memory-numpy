# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""The REUSE-or-SCRATCH rule.

A skill is reused only if it stays accurate on its old classes and ranks, ahead
of the largest gap, on both new-class score and accuracy. Skills that all tie
have no gap, so the rule then picks none.
"""


def _strongest(results, key, floor):
    """Skills above `floor` that sit before the largest gap in the ranking."""
    ranked = sorted(results, key=lambda r: r[key], reverse=True)
    if len(ranked) == 1:
        return {ranked[0]["skill"]} if ranked[0][key] > floor else set()
    values = [r[key] for r in ranked]
    gaps = [a - b for a, b in zip(values, values[1:])]
    split = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[split] <= 0:
        return set()
    return {r["skill"] for r in ranked[: split + 1] if r[key] > floor}


def can_reuse(result, score_floor=0.9):
    """Whether the new-class results alone still allow picking this skill.

    Necessary, not sufficient: old-class safety and the ranking gap also apply.
    """
    chance = result["chance"]
    floor = chance if score_floor is None else score_floor
    return result["new_score"] > floor and result["new_accuracy"] > chance


def find_best_skill(results, forgetting_margin=0.05, score_floor=0.9):
    safe = [r for r in results if r["old_accuracy"] > r["chance"] + forgetting_margin]
    if not safe:
        return None
    chance = max(r["chance"] for r in safe)
    both = _strongest(
        safe, "new_score", chance if score_floor is None else score_floor
    ) & _strongest(safe, "new_accuracy", chance)
    if not both:
        return None
    return max(
        (r for r in safe if r["skill"] in both),
        key=lambda r: (r["new_score"], r["new_accuracy"]),
    )

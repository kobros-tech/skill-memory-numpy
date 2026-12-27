# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Trace files written by runs, and the tables ``report`` derives from them.

Column meanings are in ``docs/artifacts.md``. An empty cell means the value was
not measured or does not apply; it never stands for zero.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

from .trace import OPERATIONS

KEY = ["benchmark", "method", "seed"]
COLUMNS = {
    "decision_trace.csv": KEY
    + [
        "task",
        "class_id",
        "classes_seen",
        "skills_after",
        "skill_bytes_after",
        "decision",
        "selected_skill",
        "rejection_reason",
        "eligible_count",
        "eligible_skills",
        "candidates_evaluated",
        "score_floor",
        "candidate_skill",
        "rank",
        "new_score",
        "new_accuracy",
        "chance",
        "passed_new_class_test",
        "safety_evaluated",
        "old_accuracy",
        "passed_safety",
        "status",
    ],
    "computation_trace.csv": KEY + ["operation", "calls", "samples", "seconds"],
    "skill_contribution.csv": KEY + ["metric", "id", "value"],
    "prediction_comparison.csv": KEY + ["experience", "measure", "id", "value", "n"],
}
NO_SAMPLES = {"skill_probe", "skill_state_copy", "skill_state_store"}


def environment() -> dict:
    """Where and with what a run happened. Unknown values are None."""

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    root = Path(__file__).resolve().parents[1]

    def git(*args):
        if not (root / ".git").exists():  # never report some other repository
            return None
        try:
            done = subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True
            )
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "git_commit": os.environ.get("GITHUB_SHA") or git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "numpy": version("numpy"),
        "scikit_learn": version("scikit-learn"),
        "pillow": version("pillow"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "thread_settings": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "runner_os": os.environ.get("RUNNER_OS"),
    }


def model_description(model) -> dict:
    state = model.get_state()
    return {
        "class": type(model).__name__,
        "state_values": int(sum(v.size for v in state.values())),
        "state_bytes": int(sum(v.nbytes for v in state.values())),
    }


def payload(key, trace, skills, configuration, env) -> dict:
    """``skills`` is a ``SkillMemory``, or None without a skill subsystem."""
    return {
        **dict(zip(KEY, key)),
        "configuration": configuration,
        "environment": env,
        "computation": trace.computation,
        "decisions": trace.decisions,
        "continuations": trace.continuations,
        "skill_classes": None
        if skills is None
        else [sorted(c) for c in skills.classes],
        "skill_bytes": None if skills is None else skills.nbytes(),
        "outcomes": trace.outcomes,
    }


def save(path, data) -> None:
    Path(path).write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


def load(paths) -> list[dict]:
    traces = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    traces.sort(key=lambda t: tuple(t[k] for k in KEY))
    keys = [tuple(t[k] for k in KEY) for t in traces]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate trace files for one run")
    return traces


def _new_class_counts(t) -> dict:
    decisions = t["decisions"]
    reused = [d for d in decisions if d["decision"] == "reuse"]
    return {
        "skills_created": len(t["skill_classes"]),
        "new_class_decisions": len(decisions),
        "cross_class_reuse": len(reused),
        "scratch_decisions": len(decisions) - len(reused),
        # an eligible skill was scored, and the class still started from scratch
        "rejected_reuse_attempts": sum(
            d["decision"] == "scratch" and bool(d["eligible_skills"]) for d in decisions
        ),
        "same_class_continuations": t["continuations"],
        "skills_never_reused": sum(len(c) == 1 for c in t["skill_classes"]),
    }


def tables(traces, curve_points) -> dict[str, list[dict]]:
    """``curve_points`` is ``report.curves(rows)``: accuracy and forgetting."""
    out: dict[str, list[dict]] = {name: [] for name in COLUMNS}
    for t in traces:
        key = {k: t[k] for k in KEY}

        for d in t["decisions"]:
            base = {
                **key,
                **{
                    n: d[n]
                    for n in (
                        "task",
                        "class_id",
                        "classes_seen",
                        "skills_after",
                        "skill_bytes_after",
                        "decision",
                        "score_floor",
                    )
                },
                "selected_skill": d["selected_skill"],
                "rejection_reason": d["rejection_reason"],
                "eligible_count": len(d["eligible_skills"]),
                "eligible_skills": " ".join(map(str, d["eligible_skills"])),
                "candidates_evaluated": len(d["candidates"]),
            }
            for c in d["candidates"] or [None]:
                row = dict(base)
                if c is not None:
                    row["candidate_skill"] = c["skill"]
                    row.update({k: v for k, v in c.items() if k != "skill"})
                out["decision_trace.csv"].append(row)

        for op in OPERATIONS:
            m = t["computation"][op]
            out["computation_trace.csv"].append(
                {
                    **key,
                    "operation": op,
                    "calls": m["calls"],
                    "samples": "" if op in NO_SAMPLES else m["samples"],
                    "seconds": round(m["seconds"], 4),
                }
            )

        def add(metric, value, ident="", key=key):
            out["skill_contribution.csv"].append(
                {**key, "metric": metric, "id": ident, "value": value}
            )

        if t["skill_classes"] is None:
            add("skill_subsystem", "disabled")
        else:
            for metric, value in _new_class_counts(t).items():
                add(metric, value)
            n = len(t["skill_classes"])
            add("skill_storage_bytes", t["skill_bytes"])
            add("skill_storage_bytes_per_skill", t["skill_bytes"] / n if n else "")
            for d in t["decisions"]:
                add("skills_by_classes_seen", d["skills_after"], d["classes_seen"])
                add(
                    "skill_bytes_by_classes_seen",
                    d["skill_bytes_after"],
                    d["classes_seen"],
                )
            for skill, classes in enumerate(t["skill_classes"]):
                add("classes_per_skill", len(classes), skill)
            tasks = Counter(d["task"] for d in t["decisions"])
            reused = Counter(
                d["task"] for d in t["decisions"] if d["decision"] == "reuse"
            )
            for task in sorted(tasks):
                add("reuse_by_task", reused[task], task)
            for d in sorted(t["decisions"], key=lambda d: d["class_id"]):
                add("reuse_by_class", int(d["decision"] == "reuse"), d["class_id"])
            for op, metric in [
                ("skill_training", "skill_training_seconds"),
                ("skill_probe", "skill_probe_seconds"),
            ]:
                add(metric, round(t["computation"][op]["seconds"], 4))

        def outcome(experience, measure, value, ident="", n="", key=key):
            out["prediction_comparison.csv"].append(
                {
                    **key,
                    "experience": experience,
                    "measure": measure,
                    "id": ident,
                    "value": value,
                    "n": n,
                }
            )

        for point in curve_points:
            if all(str(point[k]) == str(t[k]) for k in KEY):
                for measure in ("accuracy", "forgetting"):
                    outcome(point["experience"], measure, point[measure])
        for o in t["outcomes"]:
            outcome(o["experience"], "predictions_sha256", o["predictions_sha256"])
            for c in o["classes"]:
                outcome(
                    o["experience"],
                    "class_accuracy",
                    c["accuracy"],
                    c["class_id"],
                    c["n"],
                )
    return out


SCRATCH_ONLY_FLOOR, REUSE_FLOOR = 1.0, 0.9


def _same_predictions(traces) -> list[str]:
    """Pair scratch-only and reuse runs that differ only in ``score_floor``.

    Only floors 1.0 and 0.9 are paired, with equal benchmark, seed, settings and
    code commit. An ambiguous pair is reported, never resolved by picking one.
    """
    groups: dict = {}
    for t in traces:
        if t["skill_classes"] is None:
            continue
        settings = dict(t["configuration"]["learner"])
        floor = settings.pop("score_floor")
        if floor not in (SCRATCH_ONLY_FLOOR, REUSE_FLOOR):
            continue
        config = {
            **t["configuration"],
            "learner": settings,
            "git_commit": t["environment"].get("git_commit"),
        }
        key = (t["benchmark"], t["seed"], json.dumps(config, sort_keys=True))
        arm = "B" if floor == SCRATCH_ONLY_FLOOR else "C"
        groups.setdefault(key, {}).setdefault(arm, []).append(t)
    lines = []
    for (benchmark, seed, _), pair in sorted(groups.items()):
        if set(pair) != {"B", "C"}:
            continue
        if any(len(runs) > 1 for runs in pair.values()):
            names = sorted(t["method"] for runs in pair.values() for t in runs)
            lines.append(
                f"- {benchmark}, seed {seed}: not compared, ambiguous pair "
                f"({', '.join(names)})."
            )
            continue
        (scratch,), (reusing,) = pair["B"], pair["C"]
        b, c = (
            [o["predictions_sha256"] for o in t["outcomes"]] for t in (scratch, reusing)
        )
        if len(b) != len(c) or not b:
            verdict = "not comparable (different number of experiences)"
        else:
            verdict = "identical" if b == c else "DIFFERENT"
        reuse = _new_class_counts(reusing)["cross_class_reuse"]
        lines.append(
            f"- {benchmark}, seed {seed}: predictions {verdict}; "
            f"reuse run made {reuse} cross-class reuses."
            + ("" if reuse else " Nothing differed, so this tests nothing.")
        )
    return lines or ["- Not available: no matching scratch-only and reuse runs."]


def findings(traces, missing: int) -> str:
    """The diagnostic part of summary.md."""
    lines = ["", "## Diagnostics", ""]
    if missing:
        lines += [f"{missing} run(s) have no trace file and are not covered below.", ""]
    if not traces:
        return "\n".join(lines + ["No trace files: nothing was measured.", ""])
    methods: dict = {}
    for t in traces:
        methods.setdefault((t["benchmark"], t["method"]), []).append(t)

    lines += [
        "### Skill decisions (totals over seeds)",
        "",
        "| benchmark | method | runs | skills | new-class decisions | cross-class reuse "
        "| rejected attempts | same-class chunks |",
        "|" + "---|" * 8,
    ]
    reasons = []
    for (benchmark, method), runs in sorted(methods.items()):
        skilled = [t for t in runs if t["skill_classes"] is not None]
        if not skilled:
            lines.append(
                f"| {benchmark} | {method} | {len(runs)} | no skill subsystem | | | | |"
            )
            continue
        total: Counter = Counter()
        for t in skilled:
            total.update(_new_class_counts(t))
        lines.append(
            f"| {benchmark} | {method} | {len(runs)} | {total['skills_created']} "
            f"| {total['new_class_decisions']} | {total['cross_class_reuse']} "
            f"| {total['rejected_reuse_attempts']} "
            f"| {total['same_class_continuations']} |"
        )
        why = Counter(
            d["rejection_reason"]
            for t in skilled
            for d in t["decisions"]
            if d["rejection_reason"]
        )
        text = ", ".join(f"{k} {v}" for k, v in why.most_common()) or "none"
        reasons.append(f"- {method} ({benchmark}): {text}")
    if reasons:
        lines += ["", "Why new classes started from scratch:", "", *reasons]

    lines += [
        "",
        "### Skill storage (mean per run, stored arrays only)",
        "",
        "| benchmark | method | skills | total MB | MB per skill |",
        "|" + "---|" * 5,
    ]
    for (benchmark, method), runs in sorted(methods.items()):
        skilled = [t for t in runs if t["skill_classes"] is not None]
        if not skilled:
            continue
        count = sum(len(t["skill_classes"]) for t in skilled)
        size = sum(t["skill_bytes"] for t in skilled) / 1e6
        each = f"{size / count:.3f}" if count else ""
        lines.append(
            f"| {benchmark} | {method} | {count / len(skilled):.1f} "
            f"| {size / len(skilled):.3f} | {each} |"
        )

    lines += [
        "",
        "### Time (seconds, mean per run)",
        "",
        "`skill total` contains probing and training; do not add the columns.",
        "",
        "| benchmark | method | skill total | probing | training | consolidation "
        "| ER training | evaluation |",
        "|" + "---|" * 8,
    ]
    for (benchmark, method), runs in sorted(methods.items()):
        cells = [
            f"{sum(t['computation'][op]['seconds'] for t in runs) / len(runs):.2f}"
            for op in (
                "skill_subsystem",
                "skill_probe",
                "skill_training",
                "classifier_consolidation",
                "online_training",
                "classifier_evaluation",
            )
        ]
        lines.append(f"| {benchmark} | {method} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Do skills influence predictions?",
        "",
        "From the code, not from these measurements: skill states are not used to "
        "initialise or train the classifier, to select rehearsal samples, to "
        "consolidate or to predict. A skill error such as a full store can stop a run.",
        "",
        "Scratch-only against reuse, same settings and seed:",
        "",
        *_same_predictions(traces),
        "",
        "Timing and reuse counts do not show whether a skill is useful.",
        "",
    ]
    return "\n".join(lines)

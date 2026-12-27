# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""One tidy table for every run, and the numbers derived from it.

    python -m skill_memory.report RUNS_DIR --out comparison --expect-runs 10

Each row of results.csv is the accuracy on one task after one experience.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import artifacts
from .protocol import average_forgetting

FIELDS = [
    "benchmark",
    "method",
    "seed",
    "experience",
    "n_experiences",
    "task",
    "accuracy",
    "n_test",
    "samples_seen",
    "samples_retained",
    "seconds",
    "code_version",
    "numpy_version",
    "lr",
    "epochs",
    "split",
]


def read(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as handle:
            rows += list(csv.DictReader(handle))
    return rows


def write(path, rows, fields):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def _runs(rows):
    """(benchmark, method, seed) -> experience -> task -> row."""
    runs = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        key = r["benchmark"], r["method"], int(r["seed"])
        experience, task = int(r["experience"]), int(r["task"])
        if task in runs[key][experience]:
            raise ValueError(f"duplicate rows for run {key}")
        runs[key][experience][task] = r
    return runs


def curves(rows):
    """One entry per run and experience: stream accuracy and forgetting so far.

    Experience e must hold exactly the tasks 0 .. e-1. A run's entries stop before
    the first experience that is missing or has other tasks, because later values
    would be computed from partial data.
    """
    out = []
    for (benchmark, method, seed), steps in sorted(_runs(rows).items()):
        history = []
        for experience in range(1, max(steps) + 1):
            found = steps.get(experience, {})
            if set(found) != set(range(experience)):
                break
            tasks = [found[t] for t in range(experience)]
            history.append([float(t["accuracy"]) for t in tasks])
            out.append(
                {
                    "benchmark": benchmark,
                    "method": method,
                    "seed": seed,
                    "experience": experience,
                    "complete": experience == int(tasks[0]["n_experiences"]),
                    "accuracy": float(
                        np.average(
                            history[-1], weights=[int(t["n_test"]) for t in tasks]
                        )
                    ),
                    "forgetting": average_forgetting(history),
                    "samples_retained": int(tasks[0]["samples_retained"]),
                    "seconds": float(tasks[0]["seconds"]),
                }
            )
    return out


def summarize(rows):
    """Mean and std over COMPLETE runs. Incomplete runs are counted, not mixed in."""
    last = {}
    for point in curves(rows):
        last[point["benchmark"], point["method"], point["seed"]] = point
    groups = defaultdict(list)
    for key in _runs(rows):  # a run without any usable experience still counts
        groups[key[0], key[1]].append(last.get(key))
    out = []
    for (benchmark, method), points in sorted(groups.items()):
        done = [p for p in points if p is not None and p["complete"]]
        row = {
            "benchmark": benchmark,
            "method": method,
            "complete_runs": len(done),
            "incomplete_runs": len(points) - len(done),
        }
        for key in ("accuracy", "forgetting", "samples_retained", "seconds"):
            values = [p[key] for p in done]
            row[key] = round(float(np.mean(values)), 4) if values else ""
            row[key + "_std"] = (
                round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else ""
            )
        out.append(row)
    return out


def _diagnostics(inputs, rows, out):
    """Write the trace tables into ``out``; return their part of the summary."""
    paths = []
    for item in map(Path, inputs):
        if item.is_dir():
            paths += sorted(item.rglob("trace_*.json"))
        else:  # a run CSV: take the trace written beside it
            beside = item.with_name("trace_" + item.stem.removeprefix("run_") + ".json")
            paths += [beside] if beside.exists() else []
    traces = artifacts.load(paths)
    for name, table in artifacts.tables(traces, curves(rows)).items():
        write(out / name, table, artifacts.COLUMNS[name])
    for name in ("configuration", "environment"):
        entries = [{**{k: t[k] for k in artifacts.KEY}, name: t[name]} for t in traces]
        (out / f"{name}.json").write_text(
            json.dumps(entries, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
    traced = {tuple(str(t[k]) for k in artifacts.KEY) for t in traces}
    missing = sum(tuple(map(str, key)) not in traced for key in _runs(rows))
    return artifacts.findings(traces, missing)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="skill_memory.report")
    parser.add_argument("runs", nargs="+", help="run CSV files or folders of them")
    parser.add_argument("--out", default="comparison")
    parser.add_argument("--expect-runs", type=int, help="fail if fewer runs completed")
    args = parser.parse_args(argv)
    paths = []
    for item in map(Path, args.runs):
        paths += sorted(item.rglob("run_*.csv")) if item.is_dir() else [item]
    rows = read(paths)
    if not rows:
        sys.exit("no results found")
    table = summarize(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "results.csv", rows, FIELDS)
    write(out / "summary.csv", table, list(table[0]))
    header = [
        "method",
        "complete_runs",
        "incomplete_runs",
        "accuracy",
        "forgetting",
        "samples_retained",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    def cell(row, key):
        std = row.get(key + "_std", "")
        return f"{row[key]} ± {std}" if std != "" else str(row[key])

    lines += ["| " + " | ".join(cell(r, h) for h in header) + " |" for r in table]
    text = "\n".join(lines) + "\n" + _diagnostics(args.runs, rows, out)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    complete = sum(r["complete_runs"] for r in table)
    if args.expect_runs is not None and complete < args.expect_runs:
        sys.exit(f"only {complete} of {args.expect_runs} expected runs completed")


if __name__ == "__main__":
    main()

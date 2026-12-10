#!/usr/bin/env python3
"""Aggregate MMT-Bench subtask scores over the canonical capability groups."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--split-value", default="ALL")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    matches = [
        row
        for row in rows
        if row.get(args.split_column, "") == args.split_value
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"Expected one row with {args.split_column}={args.split_value!r}, "
            f"found {len(matches)}"
        )
    score_row = matches[0]

    groups = json.loads(args.clusters.read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or not groups:
        raise SystemExit("Capability-group JSON must be a non-empty object")

    result_rows = []
    for capability in sorted(groups):
        tasks = groups[capability]
        if not isinstance(tasks, list) or not tasks:
            raise SystemExit(f"Invalid task list for {capability}")
        missing = [task for task in tasks if task not in score_row]
        if missing:
            raise SystemExit(
                f"{capability} has tasks absent from the evaluation CSV: {missing}"
            )
        values = []
        for task in tasks:
            text = score_row[task]
            if text is None or not text.strip():
                continue
            value = float(text)
            if not math.isnan(value):
                values.append(value)
        if not values:
            raise SystemExit(f"No numeric task scores for {capability}")
        result_rows.append(
            {
                "cluster": capability,
                "mean": math.fsum(values) / len(values),
                "n_total": len(tasks),
                "n_matched": len(tasks),
                "n_used": len(values),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("cluster", "mean", "n_total", "n_matched", "n_used"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(result_rows)


if __name__ == "__main__":
    main()

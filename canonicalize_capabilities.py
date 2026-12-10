#!/usr/bin/env python3
"""Assign stable capability IDs to a reproduced three-way task partition."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_partition(path: Path) -> dict[str, list[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or len(value) != 3:
        raise SystemExit(f"Expected three capability groups in {path}")
    partition = {}
    for key, tasks in value.items():
        if not isinstance(tasks, list):
            raise SystemExit(f"Expected a task list for {key} in {path}")
        partition[str(key)] = [str(task) for task in tasks]
    flattened = [task for tasks in partition.values() for task in tasks]
    if len(flattened) != len(set(flattened)):
        raise SystemExit(f"Task assignments are not disjoint in {path}")
    return partition


def main() -> None:
    args = parse_args()
    reproduced = load_partition(args.input)
    reference = load_partition(args.reference)
    if {
        task for tasks in reproduced.values() for task in tasks
    } != {
        task for tasks in reference.values() for task in tasks
    }:
        raise SystemExit("Reproduced and reference partitions cover different tasks")

    source_keys = sorted(reproduced)
    target_keys = sorted(reference)
    best_score = -1
    best_mapping = None
    for permutation in itertools.permutations(target_keys):
        mapping = dict(zip(source_keys, permutation))
        score = sum(
            len(set(reproduced[source]) & set(reference[target]))
            for source, target in mapping.items()
        )
        if score > best_score:
            best_score = score
            best_mapping = mapping

    expected_score = sum(len(tasks) for tasks in reference.values())
    if best_score != expected_score or best_mapping is None:
        raise SystemExit(
            "Reproduced partition does not exactly match the final partition"
        )
    canonical = {
        target: sorted(reproduced[source])
        for source, target in best_mapping.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dict(sorted(canonical.items())), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

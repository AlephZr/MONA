#!/usr/bin/env bash
set -euo pipefail

archive_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stage="${1:-smoke}"

case "$stage" in
  smoke)
    while IFS= read -r script; do
      bash -n "$script"
    done < <(find "$archive_root/commands" -type f -name '*.sh' | sort)

    python - "$archive_root" <<'PY'
import hashlib
import ast
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for path in root.rglob("*.py"):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

manifest = root / "MANIFEST.sha256"
if not manifest.is_file():
    raise SystemExit("MANIFEST.sha256 is missing")

listed = set()
for line in manifest.read_text(encoding="utf-8").splitlines():
    expected, relative = line.split("  ", 1)
    path = root / relative
    if not path.is_file():
        raise SystemExit(f"Missing file listed in manifest: {relative}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch: {relative}")
    listed.add(relative)

actual_files = {
    path.relative_to(root).as_posix()
    for path in root.rglob("*")
    if path.is_file() and path.name != "MANIFEST.sha256"
    and not {".git", "__pycache__"}.intersection(path.relative_to(root).parts)
}
if listed != actual_files:
    raise SystemExit(
        f"Manifest/file-set mismatch: missing={actual_files-listed}, "
        f"extra={listed-actual_files}"
    )

for path in root.rglob("*.json"):
    json.loads(path.read_text(encoding="utf-8"))

for path in root.rglob("*.jsonl"):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError as error:
                    raise SystemExit(f"Invalid JSONL: {path}:{line_number}: {error}")

print("Smoke validation passed")
PY
    ;;

  evidence-check)
    python - "$archive_root" <<'PY'
import csv
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
evidence = json.loads((root / "EVIDENCE_MANIFEST.json").read_text(encoding="utf-8"))

def labels(path):
    groups = json.loads(path.read_text(encoding="utf-8"))
    result = {task: group for group, tasks in groups.items() for task in tasks}
    if len(result) != 162 or sum(map(len, groups.values())) != 162:
        raise SystemExit(f"Expected a duplicate-free 162-task partition: {path}")
    return result

def similarity(first, second):
    if set(first) != set(second):
        raise SystemExit("Cross-scale partitions do not cover identical tasks")
    cells = {}
    first_counts = {}
    second_counts = {}
    for task in first:
        pair = first[task], second[task]
        cells[pair] = cells.get(pair, 0) + 1
        first_counts[pair[0]] = first_counts.get(pair[0], 0) + 1
        second_counts[pair[1]] = second_counts.get(pair[1], 0) + 1
    c2 = lambda value: value * (value - 1) // 2
    true_pairs = sum(c2(value) for value in cells.values())
    first_pairs = sum(c2(value) for value in first_counts.values())
    second_pairs = sum(c2(value) for value in second_counts.values())
    total_pairs = c2(len(first))
    expected = first_pairs * second_pairs / total_pairs
    maximum = (first_pairs + second_pairs) / 2
    return (
        (true_pairs - expected) / (maximum - expected),
        true_pairs / math.sqrt(first_pairs * second_pairs),
    )

partition_root = root / "data" / "cross_scale_capabilities"
partitions = {
    model: labels(partition_root / f"{model}.json")
    for model in ("SmolVLM-256M", "SmolVLM-500M", "SmolVLM-2.2B")
}
expected_pairs = {
    ("SmolVLM-256M", "SmolVLM-500M"): (0.763, 0.861),
    ("SmolVLM-256M", "SmolVLM-2.2B"): (0.708, 0.832),
    ("SmolVLM-500M", "SmolVLM-2.2B"): (0.797, 0.885),
}
computed = []
for pair, expected in expected_pairs.items():
    actual = similarity(partitions[pair[0]], partitions[pair[1]])
    if tuple(round(value, 3) for value in actual) != expected:
        raise SystemExit(f"Cross-scale similarity mismatch for {pair}: {actual}")
    computed.append(actual)
averages = tuple(sum(row[index] for row in computed) / len(computed) for index in (0, 1))
if tuple(round(value, 3) for value in averages) != (0.756, 0.859):
    raise SystemExit(f"Cross-scale average mismatch: {averages}")

selection_root = root / "data" / "selected_indices"
index_paths = list(selection_root.glob("*_task_indices.json"))
if len(index_paths) != 1:
    raise SystemExit("Expected exactly one final selected-index manifest")
indices = json.loads(index_paths[0].read_text(encoding="utf-8"))
unique_indices = set().union(*(set(values) for values in indices.values()))
if len(unique_indices) != 33266:
    raise SystemExit("Selected indices do not match the reported 5% run")

groups = labels(root / "data" / "capability_groups" / "clustering_results.json")
mmt_path = (
    root / "results" / "aggregate" / "SmolVLM-256M-Base" /
    "SmolVLM-256M-Base_MMT-Bench_VAL_acc.csv"
)
with mmt_path.open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
all_rows = [row for row in rows if row["split"] == "ALL"]
if len(all_rows) != 1 or not set(groups).issubset(all_rows[0]):
    raise SystemExit("MMT-Bench aggregate does not retain all 162 task scores")

claim = evidence["claims"]["cross_model_value"]
if claim["task_count"] != 162:
    raise SystemExit("Evidence manifest task count is invalid")
if not math.isclose(claim["average_ari"], averages[0], abs_tol=1e-15):
    raise SystemExit("Evidence manifest ARI does not match source partitions")
if not math.isclose(claim["average_fmi"], averages[1], abs_tol=1e-15):
    raise SystemExit("Evidence manifest FMI does not match source partitions")

print(
    "Evidence validation passed: reported 5% subset; 162-task distributions; "
    f"cross-scale mean ARI={averages[0]:.3f}, FMI={averages[1]:.3f}"
)
PY
    ;;

  data-check)
    python - "$archive_root" "${2:-${FINAL_TRAIN_JSONL:-}}" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
data_root = root / "data"
manifest = json.loads(
    (data_root / "DATA_MANIFEST.json").read_text(encoding="utf-8")
)

if not sys.argv[2]:
    raise SystemExit("Usage: bash reproduce.sh data-check /path/to/final_mona_train.jsonl")
final_path = pathlib.Path(sys.argv[2])
if not final_path.is_file():
    raise SystemExit(f"Training JSONL does not exist: {final_path}")
digest = hashlib.sha256(final_path.read_bytes()).hexdigest()
if digest != manifest["final_training_stream"]["sha256"]:
    raise SystemExit("Final training JSONL checksum does not match DATA_MANIFEST.json")

record_count = 0
image_count = 0
with final_path.open(encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if set(record) - {"messages", "images"} or "messages" not in record:
            raise SystemExit(f"Unexpected final-data schema at line {line_number}")
        images = record.get("images", [])
        if not isinstance(record["messages"], list) or not isinstance(images, list):
            raise SystemExit(f"Invalid final-data fields at line {line_number}")
        for image in images:
            if not isinstance(image, str):
                raise SystemExit(f"Invalid image path at line {line_number}")
            relative_path = pathlib.PurePosixPath(image)
            if relative_path.is_absolute() or not relative_path.parts or ".." in relative_path.parts:
                raise SystemExit(
                    f"Nonportable image path at line {line_number}: {image}"
                )
            image_count += 1
        record_count += 1

if record_count != 42643:
    raise SystemExit(f"Expected 42,643 final records, found {record_count}")
if manifest["final_training_stream"]["records"] != record_count:
    raise SystemExit("Final record count does not match DATA_MANIFEST.json")

selection_root = data_root / "selected_indices"
def exactly_one(pattern):
    values = list(selection_root.glob(pattern))
    if len(values) != 1:
        raise SystemExit(f"Expected one {pattern}, found {len(values)}")
    return values[0]

indices = json.loads(exactly_one("*_task_indices.json").read_text(encoding="utf-8"))
expected_counts = {"cluster0": 13516, "cluster1": 14735, "cluster2": 14231}
if set(indices) != set(expected_counts):
    raise SystemExit(f"Unexpected capability keys: {set(indices)}")
for capability, expected in expected_counts.items():
    values = indices[capability]
    if len(values) != expected:
        raise SystemExit(
            f"{capability}: expected {expected} indices, found {len(values)}"
        )
    if min(values) < 0 or max(values) >= 665296:
        raise SystemExit(f"{capability}: source-row index outside valid range")

unique_indices = set().union(*map(set, indices.values()))
if len(unique_indices) != 33266:
    raise SystemExit(f"Expected 33,266 unique indices, found {len(unique_indices)}")

group = json.loads(exactly_one("*_group_config.json").read_text(encoding="utf-8"))
if group["group_config"] != [["cluster0"], ["cluster1"], ["cluster2"]]:
    raise SystemExit("Unexpected curriculum order")
if group["mix_ratio"] != 1 / 256:
    raise SystemExit("Unexpected replay ratio")
if group["combined_file_info"]["total_samples"] != 42643:
    raise SystemExit("Unexpected materialized curriculum size")

summary = json.loads(exactly_one("*_summary.json").read_text(encoding="utf-8"))
if summary["experiment_info"]["total_input_samples"] != 665296:
    raise SystemExit("Unexpected candidate-pool size")
if summary["overlap_statistics"]["total_unique_samples"] != 33266:
    raise SystemExit("Unexpected unique selected count in summary")

capabilities = json.loads(
    (data_root / "capability_groups" / "clustering_results.json").read_text(
        encoding="utf-8"
    )
)
if {key: len(value) for key, value in capabilities.items()} != {
    "cluster0": 58,
    "cluster1": 75,
    "cluster2": 29,
}:
    raise SystemExit("Unexpected MMT-Bench capability-group sizes")

metadata_files = list(selection_root.iterdir())
if len(metadata_files) != 5:
    raise SystemExit(f"Expected five selection metadata files, found {len(metadata_files)}")

print(
    f"Data validation passed: {record_count} records, {image_count} image "
    f"references, {len(unique_indices)} unique source indices"
)
PY
    ;;

  config-check)
    python - "$archive_root" <<'PY'
import json
import math
import pathlib
import sys
import csv

root = pathlib.Path(sys.argv[1])
metadata = root / "checkpoint_metadata"
reference = json.loads(
    (metadata / "reference_snapshots" / "training_args.json").read_text(
        encoding="utf-8"
    )
)
final = json.loads(
    (metadata / "final_selected_subset" / "training_args.json").read_text(
        encoding="utf-8"
    )
)

expected_steps = [10396, 20792, 31188, 41581]
expected_weights = [
    0.43709884518477793,
    0.3127669812828089,
    0.18763371827174066,
    0.06250045526067248,
]
if reference["applies_to_checkpoints"] != expected_steps:
    raise SystemExit("Unexpected reference snapshot steps")
if reference["checkpoint_weights"] != expected_weights:
    raise SystemExit("Unexpected checkpoint weights")
if not math.isclose(sum(expected_weights), 1.0, abs_tol=1e-12):
    raise SystemExit("Checkpoint weights are not normalized")
if (
    reference["runtime"]["world_size"] != 4
    or reference["runtime"]["effective_global_batch_size"] != 64
):
    raise SystemExit("Unexpected reference distributed-training configuration")

for configuration in (reference, final):
    adapter = configuration["adapter"]
    if not adapter["use_dora"] or adapter["rank"] != 8 or adapter["alpha"] != 8:
        raise SystemExit("Unexpected generated adapter configuration")
    optimizer = configuration["optimizer"]
    if optimizer["name"] != "adamw_torch":
        raise SystemExit("Unexpected optimizer")
    if optimizer["learning_rate"] != 0.0001 or optimizer["weight_decay"] != 0.01:
        raise SystemExit("Unexpected optimizer hyperparameters")

runtime = final["runtime"]
expected_runtime = {
    "num_train_epochs": 1.0,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "effective_train_batch_size_single_process": 16,
    "warmup_steps": None,
    "seed": 42,
    "preserve_data_order": True,
}
for key, expected in expected_runtime.items():
    if key == "warmup_steps":
        continue
    if runtime[key] != expected:
        raise SystemExit(f"Unexpected final runtime value for {key}")
if final["optimizer"]["warmup_steps"] != 50:
    raise SystemExit("Unexpected warmup steps")
if (
    final["runtime"]["world_size"] != 1
    or final["runtime"]["effective_global_batch_size"] != 16
):
    raise SystemExit("Unexpected final distributed-training configuration")
if final["expected_global_step"] != 2666:
    raise SystemExit("Unexpected final global step")

checkpoint_json = list(metadata.rglob("*.json"))
if len(checkpoint_json) != 12:
    raise SystemExit(f"Expected 12 checkpoint JSON files, found {len(checkpoint_json)}")

for adapter_path in metadata.rglob("adapter_config.json"):
    adapter = json.loads(adapter_path.read_text(encoding="utf-8"))
    if (
        adapter.get("base_model_name_or_path")
        != "HuggingFaceTB/SmolVLM-256M-Base"
        or adapter.get("use_dora") is not True
        or adapter.get("r") != 8
        or adapter.get("lora_alpha") != 8
        or adapter.get("lora_dropout") != 0.1
    ):
        raise SystemExit(f"Unexpected checkpoint adapter config: {adapter_path}")

final_state = json.loads(
    (
        metadata
        / "final_selected_subset"
        / "checkpoint-2666"
        / "trainer_state.json"
    ).read_text(encoding="utf-8")
)
if final_state["global_step"] != 2666 or final_state["epoch"] != 1.0:
    raise SystemExit("Final trainer state does not match the reported run")

result_csv = list((root / "results" / "aggregate").rglob("*.csv"))
if len(result_csv) != 8:
    raise SystemExit(f"Expected eight aggregate result CSVs, found {len(result_csv)}")

results_root = root / "results" / "aggregate"
model_root = results_root / "SmolVLM-256M-Base"

def read_csv(name):
    with (model_root / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

reported = {
    "RWQA": 100 * float(
        read_csv("SmolVLM-256M-Base_RealWorldQA_acc.csv")[0]["Overall"]
    ),
    "SQA": 100 * float(
        read_csv("SmolVLM-256M-Base_ScienceQA_VAL_acc.csv")[0]["Overall"]
    ),
    "TextVQA": float(
        read_csv("SmolVLM-256M-Base_TextVQA_VAL_acc.csv")[0]["Overall"]
    ),
    "DocVQA": float(
        read_csv("SmolVLM-256M-Base_DocVQA_VAL_acc.csv")[0]["Overall"]
    ),
    "MMT-SI": 100 * float(
        read_csv("SmolVLM-256M-Base_MMT-Bench_VAL_acc.csv")[0]["Overall"]
    ),
    "MMT-MI": 100 * float(
        read_csv("SmolVLM-256M-Base_MMT-Bench_VAL_MI_acc.csv")[0]["Overall"]
    ),
}
hallusion_row = read_csv("SmolVLM-256M-Base_HallusionBench_score.csv")[0]
reported["Hallusion"] = sum(
    float(hallusion_row[key]) for key in ("aAcc", "fAcc", "qAcc")
) / 3
expected_rounded = {
    "RWQA": 42.7,
    "Hallusion": 24.1,
    "SQA": 35.5,
    "TextVQA": 33.5,
    "DocVQA": 16.5,
    "MMT-SI": 25.5,
    "MMT-MI": 25.7,
}
for benchmark, expected in expected_rounded.items():
    if round(reported[benchmark], 1) != expected:
        raise SystemExit(
            f"{benchmark} does not match the reported rounded value: "
            f"{reported[benchmark]}"
        )

with (results_root / "capability.csv").open(
    encoding="utf-8-sig", newline=""
) as handle:
    capability_rows = {
        row["cluster"]: 100 * float(row["mean"]) for row in csv.DictReader(handle)
    }
capability_report_order = [
    capability_rows["cluster0"],
    capability_rows["cluster1"],
    capability_rows["cluster2"],
]
expected_capabilities = [
    22.06671491948262,
    27.147368421052626,
    26.185605078527036,
]
if any(
    not math.isclose(actual, expected, abs_tol=1e-12)
    for actual, expected in zip(capability_report_order, expected_capabilities)
):
    raise SystemExit("Capability results do not match the final aggregate values")

print("Configuration validation passed")
PY
    ;;

  flow-check)
    python - "$archive_root" <<'PY'
import csv
import itertools
import json
import math
import pathlib
import subprocess
import sys
import tempfile

root = pathlib.Path(sys.argv[1])
configuration = json.loads(
    (root / "pipeline_config.json").read_text(encoding="utf-8")
)
expected_stages = [
    "train-reference",
    "collect-train-gradients",
    "collect-target-gradients",
    "cluster",
    "score",
    "select",
    "prepare",
    "train-final",
    "evaluate",
    "aggregate",
]
actual_stages = [stage["id"] for stage in configuration["stages"]]
if actual_stages != expected_stages:
    raise SystemExit(
        f"Unexpected pipeline stage order: {actual_stages}"
    )

command_path = root / configuration["entrypoint"]
command_text = command_path.read_text(encoding="utf-8")
for stage in expected_stages:
    if f"  {stage})" not in command_text and stage != "train-final":
        raise SystemExit(f"Command entry point is missing stage: {stage}")
if "  train-final|train)" not in command_text:
    raise SystemExit("Command entry point is missing train-final")

pipeline_text = (root / "PIPELINE.md").read_text(encoding="utf-8")
for stage in expected_stages:
    if f"`{stage}`" not in pipeline_text:
        raise SystemExit(f"PIPELINE.md does not document stage: {stage}")

if (root / "environment" / "swift-container.md").exists():
    raise SystemExit("Unrelated Swift container note is still packaged")

subprocess.run(
    ["bash", str(command_path), "show-config"],
    check=True,
    stdout=subprocess.DEVNULL,
)

groups_path = root / "data" / "capability_groups" / "clustering_results.json"
groups = json.loads(groups_path.read_text(encoding="utf-8"))
accuracy_path = (
    root
    / "results"
    / "aggregate"
    / "SmolVLM-256M-Base"
    / "SmolVLM-256M-Base_MMT-Bench_VAL_acc.csv"
)
reported_path = root / "results" / "aggregate" / "capability.csv"

with tempfile.TemporaryDirectory(prefix="mona-flow-check-") as temporary:
    temporary_root = pathlib.Path(temporary)
    aggregate_path = temporary_root / "capability.csv"
    subprocess.run(
        [
            sys.executable,
            str(root / "aggregate_capability.py"),
            "--csv",
            str(accuracy_path),
            "--clusters",
            str(groups_path),
            "--split-value",
            "ALL",
            "--output",
            str(aggregate_path),
        ],
        check=True,
    )

    with aggregate_path.open(encoding="utf-8-sig", newline="") as handle:
        reproduced = {
            row["cluster"]: row for row in csv.DictReader(handle)
        }
    with reported_path.open(encoding="utf-8-sig", newline="") as handle:
        reported = {
            row["cluster"]: row for row in csv.DictReader(handle)
        }
    if reproduced.keys() != reported.keys():
        raise SystemExit("Capability aggregation produced different groups")
    for capability in reproduced:
        if reproduced[capability]["n_total"] != reported[capability]["n_total"]:
            raise SystemExit(f"Task-count mismatch for {capability}")
        if not math.isclose(
            float(reproduced[capability]["mean"]),
            float(reported[capability]["mean"]),
            abs_tol=1e-12,
        ):
            raise SystemExit(f"Capability-mean mismatch for {capability}")

    generated = {
        f"group{index}": groups[key]
        for index, key in enumerate(reversed(sorted(groups)))
    }
    generated_path = temporary_root / "generated.json"
    canonical_path = temporary_root / "canonical.json"
    generated_path.write_text(
        json.dumps(generated, indent=2) + "\n", encoding="utf-8"
    )
    subprocess.run(
        [
            sys.executable,
            str(root / "canonicalize_capabilities.py"),
            "--input",
            str(generated_path),
            "--reference",
            str(groups_path),
            "--output",
            str(canonical_path),
        ],
        check=True,
    )
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    expected = {
        key: sorted(value) for key, value in sorted(groups.items())
    }
    if canonical != expected:
        raise SystemExit("Capability canonicalization is inconsistent")

print("End-to-end flow validation passed")
PY
    ;;

  consistency-test)
    (
      cd "$archive_root/code"
      python consistency/test_consistency.py
    )
    ;;

  *)
    echo "Unknown stage: $stage" >&2
    echo "Available stages: smoke, evidence-check, data-check, config-check, flow-check, consistency-test" >&2
    exit 2
    ;;
esac

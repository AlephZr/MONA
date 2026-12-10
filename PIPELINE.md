# End-to-End Execution Flow

This document records the executable dependency chain for the final reported
SmolVLM-256M MONA configuration. Large external inputs are represented by
environment variables; their expected identities and hashes are recorded in
`data/DATA_MANIFEST.json`.

```text
processed candidate JSONL
        |
        v
reference training --> four reference checkpoints
        |                         |
        +--> candidate gradients  |
        +--> 162 target gradients |
                    |             |
                    v             |
          capability clustering   |
                    |             |
                    +-------------+
                    v
            influence scoring
                    |
                    v
              data selection
                    |
                    v
          final training JSONL
                    |
                    v
       final training --> checkpoint-2666
                    |
                    v
           VLMEvalKit evaluation
                    |
                    v
       aggregate CSVs and capability.csv
```

The single entry point is `commands/final_mona_smolvlm.sh`. Run commands from
the extracted `Code_and_Data` directory.

## Stage contracts

| Stage | Required external input | Produced output |
|---|---|---|
| `train-reference` | `PROCESSED_SOURCE_JSONL`, `REFERENCE_OUTPUT_ROOT` | A versioned run directory containing checkpoints 10,396, 20,792, 31,188, and 41,581 |
| `collect-train-gradients` | `PROCESSED_SOURCE_JSONL`, `REFERENCE_RUN_DIR`, `FEATURE_ROOT` | Four `grads_<chunk>.pt` and four `selfins_<chunk>.pt` files per checkpoint |
| `collect-target-gradients` | `MMT_TASK_PATHS_JSON`, `REFERENCE_RUN_DIR`, `FEATURE_ROOT` | One `grads_0.pt` and one `selfins_0.pt` per target category and checkpoint |
| `cluster` | `FEATURE_ROOT`, `MMT_TASK_PATHS_JSON`, `CAPABILITY_OUTPUT` | `CAPABILITY_OUTPUT/clustering_results.json` and diagnostics |
| `score` | `FEATURE_ROOT`, `MMT_TASK_PATHS_JSON`, `CAPABILITY_GROUPS_JSON`, `SCORE_OUTPUT` | `llava_v1_5_mix665k_influence/` and `task_selfins.pt` |
| `select` | `PROCESSED_SOURCE_JSONL`, `SCORE_OUTPUT`, `SELECTION_OUTPUT` | Capability indices, summaries, and the ordered combined JSONL |
| `prepare` | `IMAGE_ROOT`, `PREPARED_TRAIN_FILE` | A local-path final training JSONL |
| `train-final` | `PREPARED_TRAIN_FILE`, `TRAIN_OUTPUT` | The final versioned run; expected final checkpoint is 2,666 |
| `evaluate` | `FINAL_CHECKPOINT`, `EVAL_OUTPUT` | VLMEvalKit predictions and benchmark aggregate files |
| `aggregate` | `MMT_ACCURACY_CSV`, `CAPABILITY_RESULT` | Capability-level CSV |

`REFERENCE_OUTPUT_ROOT` is the parent passed to the training program.
`REFERENCE_RUN_DIR` is the versioned child created by that program and must
directly contain the four `checkpoint-*` directories.

## Reproduce selection from the source pool

Set the external locations once:

```bash
export PROCESSED_SOURCE_JSONL=/local/data/llava_v1_5_mix665k_swift.jsonl
export MMT_TASK_PATHS_JSON=/local/data/MMT-Bench_VAL/VAL_category_paths_swift.json
export REFERENCE_OUTPUT_ROOT=/local/checkpoints/reference
export FEATURE_ROOT=/local/features/mona
```

Train the reference trajectory on four processes:

```bash
bash commands/final_mona_smolvlm.sh train-reference
```

Point `REFERENCE_RUN_DIR` to the newly created versioned child, then generate
the features. The recorded execution used four chunks for the candidate pool
and one chunk for each target category:

```bash
export REFERENCE_RUN_DIR=/local/checkpoints/reference/versioned-run
export TRAIN_GRAD_GPU_IDS=0,1,2,3
export TARGET_GRAD_GPU_IDS=0
bash commands/final_mona_smolvlm.sh collect-train-gradients
bash commands/final_mona_smolvlm.sh collect-target-gradients
```

Run discovery, scoring, and selection:

```bash
export CAPABILITY_OUTPUT=/local/analysis/leiden_0.2
bash commands/final_mona_smolvlm.sh cluster

export CAPABILITY_GROUPS_JSON="$CAPABILITY_OUTPUT/clustering_results.json"
export SCORE_OUTPUT=/local/scores/leiden_0.2
bash commands/final_mona_smolvlm.sh score

export SELECTION_OUTPUT=/local/selections/final
bash commands/final_mona_smolvlm.sh select
```

The clustering command assigns stable `cluster0`, `cluster1`, and `cluster2`
IDs after verifying that the reproduced partition matches the included final
partition. These IDs are used consistently by scoring, selection, packaged
metadata, and the paper.

## Reproduce the reported final training

Use the Hugging Face training stream to rerun final training directly.
Download the JSONL as described in [Data preparation](README.md#data-preparation),
then provide the downloaded path:

```bash
export FINAL_TRAIN_JSONL=/local/data/final_mona_train.jsonl
export IMAGE_ROOT=/local/data/images
export PREPARED_TRAIN_FILE=/local/run/final_mona_train.jsonl
export REQUIRE_IMAGES=1
bash commands/final_mona_smolvlm.sh prepare

export TRAIN_OUTPUT=/local/checkpoints/final
bash commands/final_mona_smolvlm.sh train-final
```

The expected endpoint is `checkpoint-2666`. The packaged checkpoint metadata
contains no model or optimizer tensors.

## Evaluation and aggregation

The reported evaluation used MS-Swift 3.5.1, EvalScope 0.16.0, ModelScope
1.26.0, vLLM 0.8.5.post1, and the bundled VLMEvalKit `vlmeval` module 0.2rc1.
Install the recorded evaluation environment, then run:

```bash
pip install -r environment/requirements-evaluation.txt
export FINAL_CHECKPOINT=/local/checkpoints/final/versioned-run/checkpoint-2666
export EVAL_OUTPUT=/local/evaluation
bash commands/final_mona_smolvlm.sh evaluate
```

Generate the capability-level aggregate from the single-image MMT-Bench CSV:

```bash
export MMT_ACCURACY_CSV="$EVAL_OUTPUT/SmolVLM-256M-Base/SmolVLM-256M-Base_MMT-Bench_VAL_acc.csv"
export CAPABILITY_RESULT="$EVAL_OUTPUT/capability.csv"
bash commands/final_mona_smolvlm.sh aggregate
```

The seven reported benchmark aggregate CSVs and the resulting capability CSV
are included in `results/aggregate/`.

## Packaged and external boundaries

Included: method code, exact final training annotations, selected source-row
indices, capability groups, checkpoint JSON metadata, aggregate results, stage
parameters, and command interfaces.

External: source candidate annotations, MMT-Bench target JSONL files,
third-party images, base-model files, reference and final adapter weights,
optimizer states, projected gradient tensors, and raw evaluation predictions.
These items are omitted because of size, licensing, or submission-anonymity
constraints; their expected locations or identities are recorded here and in
the data manifest.

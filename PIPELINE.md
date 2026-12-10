# End-to-End Execution Flow

This document records the executable dependency chain for the final reported
SmolVLM-256M MONA configuration. Large external inputs are represented by
environment variables. The [published dataset manifest](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct/blob/main/DATA_MANIFEST.json) records the input identities and hashes.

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
       final training
```

The single entry point is `commands/run_mona.sh`. Run commands from
the repository root.

## Stage contracts

| Stage | Required external input | Produced output |
|---|---|---|
| `train-reference` | `PROCESSED_SOURCE_JSONL`, `REFERENCE_OUTPUT_ROOT` | A versioned run directory containing checkpoints 10,396, 20,792, 31,188, and 41,581 |
| `collect-train-gradients` | `PROCESSED_SOURCE_JSONL`, `REFERENCE_RUN_DIR`, `FEATURE_ROOT` | Four `grads_<chunk>.pt` and four `selfins_<chunk>.pt` files per checkpoint |
| `collect-target-gradients` | `MMT_TASK_PATHS_JSON`, `REFERENCE_RUN_DIR`, `FEATURE_ROOT` | One `grads_0.pt` and one `selfins_0.pt` per target category and checkpoint |
| `cluster` | `FEATURE_ROOT`, `MMT_TASK_PATHS_JSON`, `CAPABILITY_OUTPUT` | `CAPABILITY_OUTPUT/clustering_results.json` and diagnostics |
| `score` | `FEATURE_ROOT`, `MMT_TASK_PATHS_JSON`, `CAPABILITY_GROUPS_JSON`, `SCORE_OUTPUT` | `llava_v1_5_mix665k_influence/` and `task_selfins.pt` |
| `select` | `PROCESSED_SOURCE_JSONL`, `SCORE_OUTPUT`, `SELECTION_OUTPUT` | Capability indices, summaries, and the ordered combined JSONL |
| `prepare` | `FINAL_TRAIN_JSONL`, `IMAGE_ROOT`, `PREPARED_TRAIN_FILE` | A local-path final training JSONL |
| `train-final` | `PREPARED_TRAIN_FILE`, `TRAIN_OUTPUT` | The final versioned run; expected final checkpoint is 2,666 |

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
bash commands/run_mona.sh train-reference
```

Point `REFERENCE_RUN_DIR` to the newly created versioned child, then generate
the features. The recorded execution used four chunks for the candidate pool
and one chunk for each target category:

```bash
export REFERENCE_RUN_DIR=/local/checkpoints/reference/versioned-run
export TRAIN_GRAD_GPU_IDS=0,1,2,3
export TARGET_GRAD_GPU_IDS=0
bash commands/run_mona.sh collect-train-gradients
bash commands/run_mona.sh collect-target-gradients
```

Run discovery, scoring, and selection:

```bash
export CAPABILITY_OUTPUT=/local/analysis/leiden_0.2
bash commands/run_mona.sh cluster

export CAPABILITY_GROUPS_JSON="$CAPABILITY_OUTPUT/clustering_results.json"
export SCORE_OUTPUT=/local/scores/leiden_0.2
bash commands/run_mona.sh score

export SELECTION_OUTPUT=/local/selections/final
bash commands/run_mona.sh select
```

## Reproduce the reported final training

Use the Hugging Face training stream to rerun final training directly.
Download the JSONL as described in [Data preparation](README.md#data-preparation),
then provide the downloaded path:

```bash
export FINAL_TRAIN_JSONL=/local/data/mona_mix665k_5pct.jsonl
export IMAGE_ROOT=/local/data/images
export PREPARED_TRAIN_FILE=/local/run/final_mona_train.jsonl
export REQUIRE_IMAGES=1
bash commands/run_mona.sh prepare

export TRAIN_OUTPUT=/local/checkpoints/final
bash commands/run_mona.sh train-final
```

The reported run ends at 2,666 optimizer updates.

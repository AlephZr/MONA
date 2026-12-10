#!/usr/bin/env bash
set -euo pipefail

archive_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
stage="${1:-show-config}"

model_name_or_path="${MODEL_NAME_OR_PATH:-HuggingFaceTB/SmolVLM-256M-Base}"
candidate_pool_name="llava_v1_5_mix665k"
checkpoint_steps=(10396 20792 31188 41581)
checkpoint_weights=(
  0.43709884518477793
  0.3127669812828089
  0.18763371827174066
  0.06250045526067248
)

require_value() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Required environment variable is unset: $name" >&2
    exit 2
  fi
}

load_target_tasks() {
  require_value MMT_TASK_PATHS_JSON
  mapfile -t target_tasks < <(
    python - "$MMT_TASK_PATHS_JSON" <<'PY'
import json
import pathlib
import sys

value = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if not isinstance(value, dict):
    raise SystemExit("MMT task-path mapping must be a JSON object")
print("\n".join(value))
PY
  )
  if [[ "${#target_tasks[@]}" -ne 162 ]]; then
    echo "Expected 162 MMT-Bench target categories" >&2
    exit 2
  fi
}

target_task_file() {
  python - "$MMT_TASK_PATHS_JSON" "$1" <<'PY'
import json
import pathlib
import sys

mapping = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
value = mapping.get(sys.argv[2])
if not isinstance(value, str) or not value:
    raise SystemExit(f"Missing data path for MMT-Bench category: {sys.argv[2]}")
print(value)
PY
}

collect_gradient_chunks() {
  local input_file="$1"
  local output_dir="$2"
  local model_path="$3"
  local gpu_list="$4"
  local error_strategy="$5"
  local -a gpu_ids pids

  IFS=',' read -r -a gpu_ids <<< "$gpu_list"
  if [[ "${#gpu_ids[@]}" -eq 0 ]]; then
    echo "At least one GPU ID is required" >&2
    exit 2
  fi

  for chunk_idx in "${!gpu_ids[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpu_ids[$chunk_idx]}" \
      python "$archive_root/code/collect_grad.py" \
        --num_chunks "${#gpu_ids[@]}" \
        --chunk_idx "$chunk_idx" \
        --input_file "$input_file" \
        --output_dir "$output_dir" \
        --grad_type adamw \
        --proj_dim 8192 \
        --model_path "$model_path" \
        --error_strategy "$error_strategy" \
        --batch_size 16 \
        --seed 42 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
}

case "$stage" in
  show-config)
    python - \
      "$archive_root/pipeline_config.json" \
      "$archive_root/checkpoint_metadata/reference_snapshots/training_args.json" \
      "$archive_root/checkpoint_metadata/final_selected_subset/training_args.json" <<'PY'
import json
import pathlib
import sys

names = ("pipeline", "reference_training", "final_training")
values = {
    name: json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    for name, path in zip(names, sys.argv[1:])
}
print(json.dumps(values, indent=2))
PY
    ;;

  train-reference)
    require_value PROCESSED_SOURCE_JSONL
    require_value REFERENCE_OUTPUT_ROOT
    torchrun \
      --nproc_per_node "${REFERENCE_NPROC_PER_NODE:-4}" \
      --master_port "${REFERENCE_MASTER_PORT:-29500}" \
      "$archive_root/code/train/smolvlm_sft.py" \
      --model_name_or_path "$model_name_or_path" \
      --train_file "$PROCESSED_SOURCE_JSONL" \
      --output_dir "$REFERENCE_OUTPUT_ROOT" \
      --num_train_epochs 1 \
      --per_device_train_batch_size 4 \
      --per_device_eval_batch_size 8 \
      --gradient_accumulation_steps 4 \
      --learning_rate 0.0001 \
      --weight_decay 0.01 \
      --adam_beta1 0.9 \
      --adam_beta2 0.999 \
      --adam_epsilon 1e-8 \
      --max_grad_norm 1.0 \
      --lr_scheduler_type linear \
      --warmup_ratio 0 \
      --warmup_steps 50 \
      --optim adamw_torch \
      --bf16 True \
      --fp16 False \
      --gradient_checkpointing True \
      --dataloader_num_workers 4 \
      --dataloader_prefetch_factor 8 \
      --logging_steps 25 \
      --save_steps 10396 \
      --save_total_limit 10 \
      --report_to tensorboard \
      --remove_unused_columns False \
      --preserve_data_order False \
      --seed 42
    ;;

  collect-train-gradients)
    require_value PROCESSED_SOURCE_JSONL
    require_value REFERENCE_RUN_DIR
    require_value FEATURE_ROOT
    for ckpt in "${checkpoint_steps[@]}"; do
      collect_gradient_chunks \
        "$PROCESSED_SOURCE_JSONL" \
        "$FEATURE_ROOT/${candidate_pool_name}-ckpt${ckpt}-adamw" \
        "$REFERENCE_RUN_DIR/checkpoint-${ckpt}" \
        "${TRAIN_GRAD_GPU_IDS:-0,1,2,3}" \
        placeholder
    done
    ;;

  collect-target-gradients)
    require_value REFERENCE_RUN_DIR
    require_value FEATURE_ROOT
    load_target_tasks
    for task_name in "${target_tasks[@]}"; do
      task_file="$(target_task_file "$task_name")"
      for ckpt in "${checkpoint_steps[@]}"; do
        collect_gradient_chunks \
          "$task_file" \
          "$FEATURE_ROOT/${task_name}-ckpt${ckpt}-adamw" \
          "$REFERENCE_RUN_DIR/checkpoint-${ckpt}" \
          "${TARGET_GRAD_GPU_IDS:-0}" \
          skip
      done
    done
    ;;

  cluster)
    require_value FEATURE_ROOT
    require_value MMT_TASK_PATHS_JSON
    require_value CAPABILITY_OUTPUT
    load_target_tasks
    python "$archive_root/code/analysis/cluster_capability.py" \
      --output_path "$CAPABILITY_OUTPUT" \
      --seed 42 \
      --ckpts "${checkpoint_steps[@]}" \
      --checkpoint_weights "${checkpoint_weights[@]}" \
      --analyze_ckpts weight \
      --target_task_names "${target_tasks[@]}" \
      --validation_gradient_path "$FEATURE_ROOT/{}-ckpt{}-adamw" \
      --processing_strategy direct \
      --clustering_method leiden \
      --clustering_metric cosine \
      --similarity_threshold 0.2 \
      --resolution 1.0
    python "$archive_root/canonicalize_capabilities.py" \
      --input "$CAPABILITY_OUTPUT/clustering_results.json" \
      --reference "$archive_root/data/capability_groups/clustering_results.json" \
      --output "$CAPABILITY_OUTPUT/clustering_results.json"
    ;;

  score)
    require_value FEATURE_ROOT
    require_value MMT_TASK_PATHS_JSON
    require_value CAPABILITY_GROUPS_JSON
    require_value SCORE_OUTPUT
    load_target_tasks
    python "$archive_root/code/comp_score.py" \
      --gradient_path "$FEATURE_ROOT/{}-ckpt{}-adamw" \
      --validation_gradient_path "$FEATURE_ROOT/{}-ckpt{}-adamw" \
      --output_path "$SCORE_OUTPUT" \
      --train_file_names "$candidate_pool_name" \
      --ckpts "${checkpoint_steps[@]}" \
      --checkpoint_weights "${checkpoint_weights[@]}" \
      --target_task_names "${target_tasks[@]}" \
      --group_tasks \
      --task_groups_file "$CAPABILITY_GROUPS_JSON"
    ;;

  select)
    require_value PROCESSED_SOURCE_JSONL
    require_value SCORE_OUTPUT
    require_value SELECTION_OUTPUT
    python "$archive_root/code/select_support_data.py" \
      --train_file_names "$candidate_pool_name" \
      --train_files "$PROCESSED_SOURCE_JSONL" \
      --target_task_names cluster0 cluster1 cluster2 \
      --output_path "$SELECTION_OUTPUT" \
      --scores_path "$SCORE_OUTPUT" \
      --percentage 0.05 \
      --threshold_type dominant \
      --threshold_value 0.01 \
      --sampling_mode pool_selfins \
      --soft_temp 0 \
      --save_mode grouped \
      --seed 42 \
      --group_config "cluster0;cluster1;cluster2" \
      --mix_ratio "1/256"
    ;;

  prepare)
    require_value FINAL_TRAIN_JSONL
    require_value IMAGE_ROOT
    require_value PREPARED_TRAIN_FILE
    prepare_args=()
    if [[ -n "${REQUIRE_IMAGES:-}" ]]; then
      prepare_args+=(--require-images)
    fi
    python "$archive_root/prepare_selected_data.py" \
      --input "$FINAL_TRAIN_JSONL" \
      --image-root "$IMAGE_ROOT" \
      --output "$PREPARED_TRAIN_FILE" \
      "${prepare_args[@]}"
    ;;

  train-final|train)
    require_value PREPARED_TRAIN_FILE
    require_value TRAIN_OUTPUT
    python "$archive_root/code/train/smolvlm_sft.py" \
      --model_name_or_path "$model_name_or_path" \
      --train_file "$PREPARED_TRAIN_FILE" \
      --output_dir "$TRAIN_OUTPUT" \
      --num_train_epochs 1 \
      --per_device_train_batch_size 4 \
      --per_device_eval_batch_size 8 \
      --gradient_accumulation_steps 4 \
      --learning_rate 0.0001 \
      --weight_decay 0.01 \
      --adam_beta1 0.9 \
      --adam_beta2 0.999 \
      --adam_epsilon 1e-8 \
      --max_grad_norm 1.0 \
      --lr_scheduler_type linear \
      --warmup_ratio 0 \
      --warmup_steps 50 \
      --optim adamw_torch \
      --bf16 True \
      --fp16 False \
      --gradient_checkpointing True \
      --dataloader_num_workers 4 \
      --dataloader_prefetch_factor 8 \
      --logging_steps 25 \
      --save_steps 10000 \
      --save_total_limit 10 \
      --report_to tensorboard \
      --remove_unused_columns False \
      --preserve_data_order True \
      --seed 42
    ;;

  evaluate)
    require_value FINAL_CHECKPOINT
    require_value EVAL_OUTPUT
    swift eval \
      --model "$model_name_or_path" \
      --use_hf true \
      --ckpt_dir "$FINAL_CHECKPOINT" \
      --merge_lora true \
      --eval_backend VLMEvalKit \
      --infer_backend vllm \
      --eval_output_dir "$EVAL_OUTPUT" \
      --eval_dataset \
        RealWorldQA \
        HallusionBench \
        ScienceQA_VAL \
        TextVQA_VAL \
        DocVQA_VAL \
        MMT-Bench_VAL \
        MMT-Bench_VAL_MI
    ;;

  aggregate)
    require_value MMT_ACCURACY_CSV
    require_value CAPABILITY_RESULT
    python "$archive_root/aggregate_capability.py" \
      --csv "$MMT_ACCURACY_CSV" \
      --clusters "$archive_root/data/capability_groups/clustering_results.json" \
      --split-value ALL \
      --output "$CAPABILITY_RESULT"
    ;;

  evaluation-datasets)
    printf '%s\n' \
      RealWorldQA \
      HallusionBench \
      ScienceQA_VAL \
      TextVQA_VAL \
      DocVQA_VAL \
      MMT-Bench_VAL \
      MMT-Bench_VAL_MI
    ;;

  *)
    echo "Unknown stage: $stage" >&2
    echo "See PIPELINE.md for stages, inputs, outputs, and examples." >&2
    exit 2
    ;;
esac

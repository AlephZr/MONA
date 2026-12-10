# Final Reported Configuration

This archive is scoped to the MONA configuration used for the reported
SmolVLM-256M result.

## Selection

| Setting | Reported value |
|---|---|
| Candidate pool | LLaVA-1.5-mix-665k, processed size 665,296 |
| Selection model | `HuggingFaceTB/SmolVLM-256M-Base` |
| Target-task set | MMT-Bench validation categories |
| Reference snapshots | `checkpoint-10396`, `checkpoint-20792`, `checkpoint-31188`, `checkpoint-41581` |
| Snapshot epochs | `0.25`, `0.50`, `0.75`, `1.00` |
| Reference-training processes / effective global batch | `4 / 64` |
| Update signal | AdamW |
| Projection dimension | 8,192 |
| Capability discovery | Leiden on cosine graph |
| Similarity threshold | `tau = 0.2` |
| Leiden resolution | `1.0` |
| Representation processing | direct |
| Capability order | `cluster0`, `cluster1`, `cluster2` |
| Attribution filter | dominant, `delta = 0.01` |
| Budget allocation | `pool_selfins` |
| Ranking | hard (`soft_temp = 0`) |
| Unique selected budget | 5% = 33,266 examples |
| Replay retained proportion | `rho = 1/256` = `0.00390625` |
| Materialized training records | 42,643 |
| Random seed | 42 |
| Selection artifact ID | `leiden_0.2_0-1-2_dominant-0.01` |

The normalized checkpoint weights, computed from the mean learning rate within
each trajectory stage, are:

| Checkpoint | Mean learning rate | Normalized weight |
|---:|---:|---:|
| 10,396 | `8.747175508032469e-05` | `0.43709884518477793` |
| 20,792 | `6.259059497724592e-05` | `0.3127669812828089` |
| 31,188 | `3.754905973850858e-05` | `0.18763371827174066` |
| 41,581 | `1.2507524499771256e-05` | `0.06250045526067248` |

The weights sum to one within floating-point precision. The included
`*_task_indices.json`, `*_group_config.json`, and
[Hugging Face training JSONL](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct) record the unique selection,
curriculum/replay materialization, and exact final stream, respectively.

## Final selected-subset training

| Setting | Reported value |
|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Base` |
| Adapter | LoRA with DoRA |
| LoRA rank / alpha / dropout | `8 / 8 / 0.1` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `down_proj`, `up_proj`, `gate_proj` |
| Epochs | 1 |
| Per-device batch size | 4 |
| Gradient accumulation | 4 |
| Training processes | 1 |
| Effective batch size, one process | 16 |
| Optimizer | `adamw_torch` |
| Learning rate / weight decay | `1e-4 / 0.01` |
| Adam betas / epsilon | `0.9, 0.999 / 1e-8` |
| LR schedule / warmup | linear / 50 steps |
| Maximum gradient norm | 1.0 |
| Precision | bfloat16 |
| Gradient checkpointing | enabled |
| Data order | preserved |
| Data-loader workers / prefetch | `4 / 8` |
| Logging interval | 25 steps |
| Seed | 42 |
| Final checkpoint | `checkpoint-2666` |

Machine-readable copies are in
`checkpoint_metadata/final_selected_subset/training_args.json` and
`checkpoint_metadata/reference_snapshots/training_args.json`. Adapter configs
and trainer states are copied directly from the corresponding checkpoints;
weight and optimizer binaries are excluded.

## Final evaluation

`results/aggregate/` contains the final aggregate CSVs for RealWorldQA,
HallusionBench, ScienceQA validation, TextVQA validation, DocVQA validation,
MMT-Bench validation (single-image and multi-image), plus the capability-level
summary used in the paper.

The recorded evaluator stack is MS-Swift 3.5.1, EvalScope 0.16.0, ModelScope
1.26.0, vLLM 0.8.5.post1, and the bundled VLMEvalKit `vlmeval` module 0.2rc1.
The exact evaluation and capability-aggregation commands are in `PIPELINE.md`
and `commands/final_mona_smolvlm.sh`.

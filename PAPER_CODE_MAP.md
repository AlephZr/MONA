# Paper-to-Code Map

This document maps each MONA method step to the implementation shipped in this
archive. Source comments use paper section titles and LaTeX labels because
those identifiers remain stable if pagination or rendered section numbers
change during final typesetting.

## Core method

| Paper location | Method step | Implementation | Produced or consumed artifact |
|---|---|---|---|
| Main paper, *Intrinsic Capability Discovery via Dynamics* (`sec:discovery`); Appendix *AdamW update signal* (`app:adamw`) | Form a per-example optimizer-space update signal from the LoRA trainable parameters and the optimizer state at a model snapshot. | `code/utils/gradient_utils.py`: `AdamWProcessor`, `load_optimizer_state`, and `GradCollector.compute_gradients_and_influence`; model adapters in `code/collect_grad.py` and `code/collect_grad_llava.py`. | `grads_<chunk>.pt` before merging |
| Appendix Eq. `eq:adamw_update`; Algorithm `alg:core_exp`, Phase 1 | Apply a fixed Rademacher projection to the optimizer-space vector. | `code/utils/gradient_utils.py`: `setup_projector` and `GradCollector.collect_projected_gradients`. | Projected vectors in `grads_<chunk>.pt` |
| Appendix *Self-Influence* (`app:self`) | Record a raw-gradient magnitude during the same per-example backward pass, then aggregate it across snapshots with normalized stage weights. | `code/utils/gradient_utils.py`: `GradCollector.compute_self_influence`; `code/comp_score.py`: `process_single_checkpoint`, `process_single_training_file`, and `calculate_task_selfins`. | `selfins_<chunk>.pt`, `selfins_weighted`, and `task_selfins.pt` |
| Main paper `sec:discovery`; Algorithm `alg:core_exp`, Phase 1 | Normalize stage weights, aggregate projected sample features across snapshots, and average them within each target subtask. | `code/utils/gradient_loader.py`: `GradientDataLoader.collect_gradients` and `_update_weighted_gradients`; `code/analysis/cluster_capability.py`: `TaskVectorProcessor.aggregate_representations`. | One trajectory vector per target subtask |
| Main paper `sec:discovery`; Algorithm `alg:core_exp`, Phase 1 | Construct the task graph using cosine similarity greater than `tau`, then discover capabilities with Leiden community detection. | `code/analysis/cluster_capability.py`: `GraphClusterer._build_similarity_graph`, `_leiden_clustering`, and `TaskRepresentationAnalyzer.cluster_task_representations`. | `clustering_results.json` under `data/capability_groups/` |
| Main paper, *Capability Attribution* (`sec:cap_attr`); Appendix *Trajectory Alignment Objective* (`app:traj_influence`) | Compute checkpoint-wise cosine alignment between each training example and target examples, average within a capability, and sum with normalized stage weights. | `code/utils/utils.py`: `calculate_influence_score`; `code/comp_score.py`: `process_target_task` and `process_single_training_file`. | Per-capability `*_weighted` influence columns |
| Main paper `sec:cap_attr`; Algorithm `alg:core_exp`, Phase 2 | Assign an example to every capability whose influence lies within tolerance `delta` of its maximum influence. | `code/select_support_data.py`: `ThresholdFilter._apply_dominant_threshold`, selected with `--threshold_type dominant --threshold_value <delta>`. | Overlapping capability-specific index pools |
| Main paper, *Curriculum Arrangement* (`sec:budget`); Algorithm `alg:core_exp`, Phase 3 | Allocate capability quotas in proportion to the mean self-influence of each attributed pool. | `code/select_support_data.py`: `PoolSelfinsSamplingStrategy`, selected with `--sampling_mode pool_selfins`. | Capability-wise sample quotas and index lists |
| Main paper `sec:budget`; Algorithm `alg:core_exp`, Phase 3 | Rank each capability pool by trajectory influence and select high-ranking examples, materializing duplicates only once in the combined subset. | `code/select_support_data.py`: `TaskProcessor.process_tasks`, `DataSelector._select_task_samples`, and the logical-versus-physical index handling in `PoolSelfinsSamplingStrategy`. | `*_task_indices.json` and the combined selected subset |
| Appendix *Hard vs. Stochastic Sampling* (`app:soft_sampling`) | Optionally sample from a softmax distribution over trajectory influence instead of taking the hard ranking. | `code/select_support_data.py`: `DataSelector.softmax_weighted_sampling`; enabled by a positive `--soft_temp`. | Soft-sampling ablation subsets |
| Main paper, *Curriculum Sequence* under `sec:curation`; Algorithm `alg:core_exp`, Phase 3 | Materialize capabilities in the order inferred from stage-wise self-influence growth and replay a `rho` fraction of earlier phases. | `code/select_support_data.py`: `GroupConfigParser` and `DataSaver.save_grouped_data`; the inferred order is supplied through `--group_config` and replay through `--mix_ratio`. The final values are recorded in `FINAL_RUN.md` and the included `*_group_config.json`. | Ordered group files and `*_group_config.json` |

## Executable flow

`PIPELINE.md` connects these method modules into the exact final execution
order. `commands/final_mona_smolvlm.sh` provides every stage from reference
training and feature collection through final evaluation. The stage contracts
and feature-file naming convention are also available in
`pipeline_config.json`.

## Implementation notes

- `load_gradients` L2-normalizes the projected update features before
  `calculate_influence_score` applies a matrix product. Consequently, that
  product is the cosine-alignment term defined in `app:traj_influence`.
- The curriculum order is inferred during experiment analysis and recorded as
  a selection configuration. `select_support_data.py` validates and
  materializes that order.
- Alternative clustering and sampling classes in the same source files are
  ablations or diagnostics. They are not presented as the default MONA path.

## Navigation convention

Search the source tree for `Paper reference:` or for a LaTeX label from the
table above. General-purpose parsing, logging, visualization, and storage code
does not carry a paper reference because it is not a novel method step.

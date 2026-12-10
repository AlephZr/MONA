# Reviewer-First Claim and Evidence Guide

This guide leads with the contributions that the archive can verify most
directly. `EVIDENCE_MANIFEST.json` provides the same evidence map in a
machine-readable form, and `bash reproduce.sh evidence-check` recomputes its
key quantities without a GPU.

## 1. Method novelty and implementation correspondence

MONA organizes instruction data through four connected model-oriented steps:
target subtasks are represented by optimizer-space learning trajectories,
grouped as latent capabilities, used for soft multi-capability attribution,
and converted into a demand-aware staged curriculum with replay.

- `PAPER_CODE_MAP.md` maps every method phase, equation, and algorithm step to
  its implementing functions.
- `code/analysis/cluster_capability.py`, `code/comp_score.py`, and
  `code/select_support_data.py` implement discovery, trajectory attribution,
  allocation, and curriculum construction.
- `PIPELINE.md`, `pipeline_config.json`, and
  `commands/final_mona_smolvlm.sh` connect these components into the reported
  execution flow.

## 2. Core hypothesis: transferable capability structure

The archive includes task-to-capability assignments rather than only a plot or
summary statistic. The three cross-scale partitions each cover the same 162
MMT-Bench target categories. Recomputing partition agreement gives:

| Model pair | ARI | FMI |
|---|---:|---:|
| SmolVLM-256M / SmolVLM-500M | 0.763 | 0.861 |
| SmolVLM-256M / SmolVLM-2.2B | 0.708 | 0.832 |
| SmolVLM-500M / SmolVLM-2.2B | 0.797 | 0.885 |
| Average | 0.756 | 0.859 |

The source partitions are in `data/cross_scale_capabilities/`. These metrics
are invariant to arbitrary cluster names and are recomputed from task
co-membership by `evidence-check`. The final-run capability assignment and
its three capability-level scores are separately retained in
`data/capability_groups/` and `results/aggregate/capability.csv`.

## 3. Data efficiency and exact selected subset

The row-index manifests identify the 33,266 unique examples used by the
reported 5% selection protocol from the exact 665,296-record candidate
snapshot. The included 42,643-record
JSONL is the final ordered curriculum after multi-capability membership and
replay are materialized. This gives a direct chain from source snapshot hash,
through selected indices and overlap statistics, to the final training input.

- `data/DATA_MANIFEST.json`: source hashes, counts, schema, and licensing
  boundary;
- `data/selected_indices/`: indices, per-capability counts, overlaps, order,
  replay, and selection report;
- [Hugging Face training JSONL](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct): final training stream in paper order;
- `checkpoint_metadata/final_selected_subset/`: final configuration and
  trainer-state metadata;
- `results/aggregate/`: aggregate outputs for the reported final run.

## 4. Beyond a single average

The final MMT-Bench aggregate retains scores for all 162 target categories,
not only `Overall`. The package also retains three capability-level means and
counts, the task-to-capability map, capability-wise selected counts, exclusive
counts, and multi-capability overlap composition. Together these expose the
distribution of outcomes across tasks and capabilities and the distribution
of selected data across capability pools.

Run the following for the shortest evidence audit:

```bash
bash reproduce.sh smoke
bash reproduce.sh evidence-check
```

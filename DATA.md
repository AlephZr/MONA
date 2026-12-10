# Data and artifact documentation

## Final training data

Download `final_mona_train.jsonl` from the [MONA dataset](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct).
The file preserves the original curriculum order, 42,643 training records
and 33,266 unique examples. Its optional `images` entries are paths relative
to a local image root. See [Data preparation](README.md#data-preparation) for
the pinned download and path conversion commands.

## Selection metadata

`data/selected_indices/` contains the five derived records for the final
configuration:

- `*_task_indices.json`: attributed source-row indices for each capability;
- `*_summary.json`: source size, selected counts, and overlap statistics;
- `*_report.txt`: readable selection summary;
- `*_shared_breakdown.json`: pairwise and three-way overlap counts;
- `*_group_config.json`: curriculum order, replay, and materialized group sizes.

The capability lists contain 13,516, 14,735, and 14,231 indices for
`cluster0`, `cluster1`, and `cluster2`, respectively. Their union contains
33,266 source examples under the reported 5% budget for the 665,296-record
processed candidate pool. Capability overlap and curriculum replay produce the 42,643 ordered
records in the final JSONL.

`data/capability_groups/clustering_results.json` contains the final mapping
from MMT-Bench validation categories to the three discovered capabilities.

`data/cross_scale_capabilities/` contains the three task partitions used for
the cross-scale consistency analysis. Each JSON file assigns the same 162
target categories to a model-induced capability partition. Cluster identifiers
are arbitrary; `bash reproduce.sh evidence-check` compares task
co-membership and reproduces all pairwise ARI/FMI values and their averages.

## Exact source snapshots

The selection indices refer to the row order of the processed candidate file,
not to an arbitrary copy of similarly named annotations:

| Artifact | Records | SHA256 |
|---|---:|---|
| `TinyLLaVA_train/dataset/text_files/llava_v1_5_mix665k_swift.jsonl` | 665,296 | `35861e88f1452157d61c4943ac3e12512ed5ddef5676d37175ba720f4f2f8f5f` |
| `TinyLLaVA_train/dataset/text_files/llava_v1_5_mix665k.json` | 665,298 | `ce959ce6e23073ee1cd1a8a2ef1c633768c10d4174327b8b2dc7113b91af6cf8` |

The raw JSON snapshot has two more records and is not a row-for-row
replacement for the processed JSONL. This does not affect use of the published
final training stream, which already materializes the selected samples in
their training order.

The exact hashes for the MMT-Bench category mapping and category-path mapping
are recorded in `data/DATA_MANIFEST.json`.

See the Hugging Face dataset card for annotation sources and applicable terms.

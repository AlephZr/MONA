#!/usr/bin/env python3
"""Utilities for comparing clustering results across models.

This module focuses on label-invariant consistency metrics. Cluster names
like "cluster_0" are treated as arbitrary symbols and do not need to match
across runs/models.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)


@dataclass
class PairwiseConsistency:
    """Container for pairwise consistency metrics."""

    model_a: str
    model_b: str
    n_overlap: int
    overlap_ratio_a: float
    overlap_ratio_b: float
    ari: Optional[float]
    nmi: Optional[float]
    fmi: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n_overlap": self.n_overlap,
            "overlap_ratio_a": self.overlap_ratio_a,
            "overlap_ratio_b": self.overlap_ratio_b,
            "ari": self.ari,
            "nmi": self.nmi,
            "fmi": self.fmi,
        }


class ClusteringConsistencyAnalyzer:
    """Analyze consistency across multiple clustering outputs.

    Input format:
        {
          "model_name": {
            "cluster_0": [sample_id, ...],
            "cluster_1": [...],
            ...
          },
          ...
        }

    Notes:
    - Cluster keys are treated as nominal labels only.
    - ARI/NMI/FMI are permutation-invariant to cluster ids.
    """

    def __init__(
        self,
        model_clusterings: Dict[str, Dict[str, List[Any]]],
        *,
        require_same_universe: bool = False,
    ) -> None:
        if not model_clusterings:
            raise ValueError("model_clusterings is empty")

        self.model_clusterings = model_clusterings
        self.model_names = list(model_clusterings.keys())
        self.require_same_universe = require_same_universe

        self._id_orders: Dict[str, List[Any]] = {}
        self._label_vectors: Dict[str, np.ndarray] = {}
        self._id_sets: Dict[str, set] = {}

        self._build_model_label_vectors()
        if require_same_universe:
            self._assert_same_universe()

    @staticmethod
    def _stable_sort_ids(ids: Iterable[Any]) -> List[Any]:
        return sorted(ids, key=lambda x: (str(type(x)), repr(x)))

    @staticmethod
    def _clusters_to_item_to_label(clusters: Dict[str, List[Any]]) -> Dict[Any, int]:
        item_to_label: Dict[Any, int] = {}
        for label_idx, cluster_name in enumerate(sorted(clusters.keys())):
            for item in clusters[cluster_name]:
                if item in item_to_label:
                    raise ValueError(
                        f"Item {item!r} appears in multiple clusters within one model"
                    )
                item_to_label[item] = label_idx
        return item_to_label

    def _build_model_label_vectors(self) -> None:
        for model_name, clusters in self.model_clusterings.items():
            item_to_label = self._clusters_to_item_to_label(clusters)
            id_order = self._stable_sort_ids(item_to_label.keys())
            labels = np.array([item_to_label[item] for item in id_order], dtype=np.int64)

            self._id_orders[model_name] = id_order
            self._id_sets[model_name] = set(id_order)
            self._label_vectors[model_name] = labels

    def _assert_same_universe(self) -> None:
        base_name = self.model_names[0]
        base_set = self._id_sets[base_name]
        for model_name in self.model_names[1:]:
            if self._id_sets[model_name] != base_set:
                raise ValueError(
                    "Data universe mismatch: "
                    f"{base_name} has {len(base_set)} items, "
                    f"{model_name} has {len(self._id_sets[model_name])} items"
                )

    def _aligned_labels(self, model_a: str, model_b: str) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        ids_a = self._id_sets[model_a]
        ids_b = self._id_sets[model_b]
        common_ids = self._stable_sort_ids(ids_a.intersection(ids_b))

        if len(common_ids) < 2:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), common_ids

        map_a = self._clusters_to_item_to_label(self.model_clusterings[model_a])
        map_b = self._clusters_to_item_to_label(self.model_clusterings[model_b])

        labels_a = np.array([map_a[item] for item in common_ids], dtype=np.int64)
        labels_b = np.array([map_b[item] for item in common_ids], dtype=np.int64)
        return labels_a, labels_b, common_ids

    def compute_pairwise_consistency(self) -> List[PairwiseConsistency]:
        """Compute permutation-invariant pairwise metrics across all model pairs."""
        results: List[PairwiseConsistency] = []
        for model_a, model_b in combinations(self.model_names, 2):
            labels_a, labels_b, common_ids = self._aligned_labels(model_a, model_b)

            n_overlap = len(common_ids)
            overlap_ratio_a = n_overlap / max(len(self._id_sets[model_a]), 1)
            overlap_ratio_b = n_overlap / max(len(self._id_sets[model_b]), 1)

            if n_overlap < 2:
                metrics = PairwiseConsistency(
                    model_a=model_a,
                    model_b=model_b,
                    n_overlap=n_overlap,
                    overlap_ratio_a=overlap_ratio_a,
                    overlap_ratio_b=overlap_ratio_b,
                    ari=None,
                    nmi=None,
                    fmi=None,
                )
            else:
                metrics = PairwiseConsistency(
                    model_a=model_a,
                    model_b=model_b,
                    n_overlap=n_overlap,
                    overlap_ratio_a=overlap_ratio_a,
                    overlap_ratio_b=overlap_ratio_b,
                    ari=float(adjusted_rand_score(labels_a, labels_b)),
                    nmi=float(normalized_mutual_info_score(labels_a, labels_b)),
                    fmi=float(fowlkes_mallows_score(labels_a, labels_b)),
                )
            results.append(metrics)

        return results

    def summarize_pairwise(self, pairwise: Optional[List[PairwiseConsistency]] = None) -> Dict[str, Any]:
        if pairwise is None:
            pairwise = self.compute_pairwise_consistency()

        def _safe_mean(values: Sequence[Optional[float]]) -> Optional[float]:
            valid = [v for v in values if v is not None and not math.isnan(v)]
            if not valid:
                return None
            return float(np.mean(valid))

        return {
            "n_models": len(self.model_names),
            "n_pairs": len(pairwise),
            "mean_ari": _safe_mean([p.ari for p in pairwise]),
            "mean_nmi": _safe_mean([p.nmi for p in pairwise]),
            "mean_fmi": _safe_mean([p.fmi for p in pairwise]),
        }

    def trend_analysis(self, ordered_models: List[str]) -> List[Dict[str, Any]]:
        """Analyze consistency trend along an explicit model order.

        Example order:
            ["SmolVLM-256M-Base", "SmolVLM-500M-Base", "SmolVLM-Base"]
        """
        if len(ordered_models) < 2:
            raise ValueError("ordered_models must contain at least two models")

        existing = set(self.model_names)
        missing = [m for m in ordered_models if m not in existing]
        if missing:
            raise ValueError(f"Models not found in analyzer: {missing}")

        pairwise = self.compute_pairwise_consistency()
        lookup: Dict[Tuple[str, str], PairwiseConsistency] = {}
        for r in pairwise:
            lookup[(r.model_a, r.model_b)] = r
            lookup[(r.model_b, r.model_a)] = r

        trend: List[Dict[str, Any]] = []
        for i in range(len(ordered_models) - 1):
            a = ordered_models[i]
            b = ordered_models[i + 1]
            p = lookup[(a, b)]
            trend.append(
                {
                    "from": a,
                    "to": b,
                    "ari": p.ari,
                    "nmi": p.nmi,
                    "fmi": p.fmi,
                    "n_overlap": p.n_overlap,
                }
            )
        return trend

    def consensus_matrix(
        self,
        models: Optional[List[str]] = None,
        max_items: int = 2000,
    ) -> Dict[str, Any]:
        """Build a co-assignment consensus matrix.

        To prevent O(N^2) explosion, this method caps item count with max_items.
        """
        if models is None:
            models = list(self.model_names)
        if not models:
            raise ValueError("models cannot be empty")

        for m in models:
            if m not in self.model_names:
                raise ValueError(f"Unknown model: {m}")

        common = set(self._id_sets[models[0]])
        for m in models[1:]:
            common &= self._id_sets[m]

        common_ids = self._stable_sort_ids(common)
        if len(common_ids) == 0:
            raise ValueError("No common items across selected models")

        if len(common_ids) > max_items:
            common_ids = common_ids[:max_items]

        n = len(common_ids)
        numerator = np.zeros((n, n), dtype=np.float32)
        denominator = np.zeros((n, n), dtype=np.float32)

        for model_name in models:
            item_to_label = self._clusters_to_item_to_label(self.model_clusterings[model_name])
            labels = np.array([item_to_label[item] for item in common_ids], dtype=np.int64)

            # all common_ids exist in the model by construction
            denominator += 1.0

            unique_labels = np.unique(labels)
            for lb in unique_labels:
                idx = np.where(labels == lb)[0]
                numerator[np.ix_(idx, idx)] += 1.0

        with np.errstate(divide="ignore", invalid="ignore"):
            consensus = np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0,
            )

        np.fill_diagonal(consensus, 1.0)

        return {
            "item_ids": common_ids,
            "matrix": consensus,
            "n_items": n,
            "n_models": len(models),
        }

    def match_clusters_by_jaccard(self, model_a: str, model_b: str) -> Dict[str, Any]:
        """Optional post-hoc cluster matching for interpretability.

        This is NOT required for ARI/NMI/FMI, but helps answer
        "which cluster in A corresponds to which cluster in B".
        """
        if model_a not in self.model_names or model_b not in self.model_names:
            raise ValueError("model_a/model_b not found")

        clusters_a = self.model_clusterings[model_a]
        clusters_b = self.model_clusterings[model_b]

        keys_a = list(sorted(clusters_a.keys()))
        keys_b = list(sorted(clusters_b.keys()))

        sets_a = [set(clusters_a[k]) for k in keys_a]
        sets_b = [set(clusters_b[k]) for k in keys_b]

        score = np.zeros((len(keys_a), len(keys_b)), dtype=np.float64)
        for i, sa in enumerate(sets_a):
            for j, sb in enumerate(sets_b):
                union = sa | sb
                score[i, j] = (len(sa & sb) / len(union)) if union else 0.0

        # Try Hungarian (best one-to-one), fallback to greedy if scipy unavailable.
        matches: List[Tuple[int, int]] = []
        try:
            from scipy.optimize import linear_sum_assignment  # type: ignore

            row_ind, col_ind = linear_sum_assignment(1.0 - score)
            matches = list(zip(row_ind.tolist(), col_ind.tolist()))
        except (ImportError, ModuleNotFoundError):
            used_rows = set()
            used_cols = set()
            flat = [
                (score[i, j], i, j)
                for i in range(score.shape[0])
                for j in range(score.shape[1])
            ]
            for _, i, j in sorted(flat, key=lambda x: x[0], reverse=True):
                if i in used_rows or j in used_cols:
                    continue
                used_rows.add(i)
                used_cols.add(j)
                matches.append((i, j))

        matched = []
        for i, j in matches:
            matched.append(
                {
                    "cluster_a": keys_a[i],
                    "cluster_b": keys_b[j],
                    "jaccard": float(score[i, j]),
                    "intersection": int(len(sets_a[i] & sets_b[j])),
                    "union": int(len(sets_a[i] | sets_b[j])),
                }
            )

        return {
            "model_a": model_a,
            "model_b": model_b,
            "matches": matched,
        }

    @classmethod
    def from_json_files(cls, model_to_file: Dict[str, str], **kwargs: Any) -> "ClusteringConsistencyAnalyzer":
        clusterings: Dict[str, Dict[str, List[Any]]] = {}
        for model_name, path in model_to_file.items():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError(f"Invalid clustering json at {path}: expected dict")
            clusterings[model_name] = data
        return cls(clusterings, **kwargs)

    def export_report(self, output_dir: str, ordered_models: Optional[List[str]] = None) -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)

        pairwise = self.compute_pairwise_consistency()
        summary = self.summarize_pairwise(pairwise)

        pairwise_json = os.path.join(output_dir, "pairwise_consistency.json")
        with open(pairwise_json, "w", encoding="utf-8") as f:
            json.dump([p.to_dict() for p in pairwise], f, ensure_ascii=False, indent=2)

        pairwise_csv = os.path.join(output_dir, "pairwise_consistency.csv")
        with open(pairwise_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "model_a",
                    "model_b",
                    "n_overlap",
                    "overlap_ratio_a",
                    "overlap_ratio_b",
                    "ari",
                    "nmi",
                    "fmi",
                ],
            )
            writer.writeheader()
            for item in pairwise:
                writer.writerow(item.to_dict())

        summary_json = os.path.join(output_dir, "consistency_summary.json")
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        outputs = {
            "pairwise_json": pairwise_json,
            "pairwise_csv": pairwise_csv,
            "summary_json": summary_json,
        }

        if ordered_models is not None:
            trend = self.trend_analysis(ordered_models)
            trend_json = os.path.join(output_dir, "consistency_trend.json")
            with open(trend_json, "w", encoding="utf-8") as f:
                json.dump(trend, f, ensure_ascii=False, indent=2)
            outputs["trend_json"] = trend_json

        return outputs

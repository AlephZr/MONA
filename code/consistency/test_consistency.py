#!/usr/bin/env python3
"""Tests for consistency analyzer in standalone package.

Run:
  python consistency/test_consistency.py
"""

from __future__ import annotations

import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from consistency.analyzer import ClusteringConsistencyAnalyzer


class ClusteringConsistencyTests(unittest.TestCase):
    def test_permutation_invariance(self) -> None:
        model_clusterings = {
            "A": {"cluster_0": [1, 2, 3], "cluster_1": [4, 5, 6]},
            "B": {"cluster_99": [4, 5, 6], "cluster_42": [1, 2, 3]},
        }
        analyzer = ClusteringConsistencyAnalyzer(model_clusterings)
        pair = analyzer.compute_pairwise_consistency()[0]

        self.assertAlmostEqual(pair.ari or 0.0, 1.0, places=9)
        self.assertAlmostEqual(pair.nmi or 0.0, 1.0, places=9)
        self.assertAlmostEqual(pair.fmi or 0.0, 1.0, places=9)

    def test_partial_overlap(self) -> None:
        model_clusterings = {
            "A": {"cluster_0": [1, 2, 3], "cluster_1": [4, 5, 6]},
            "B": {"cluster_0": [1, 2, 4], "cluster_1": [3, 5, 7]},
        }
        analyzer = ClusteringConsistencyAnalyzer(model_clusterings)
        pair = analyzer.compute_pairwise_consistency()[0]

        self.assertEqual(pair.n_overlap, 5)
        self.assertIsNotNone(pair.ari)
        self.assertIsNotNone(pair.nmi)
        self.assertIsNotNone(pair.fmi)

    def test_consensus_matrix_shape(self) -> None:
        model_clusterings = {
            "A": {"cluster_0": [1, 2], "cluster_1": [3, 4]},
            "B": {"cluster_x": [1, 3], "cluster_y": [2, 4]},
        }
        analyzer = ClusteringConsistencyAnalyzer(model_clusterings)
        result = analyzer.consensus_matrix(max_items=10)

        self.assertEqual(result["n_items"], 4)
        self.assertEqual(result["matrix"].shape, (4, 4))


if __name__ == "__main__":
    unittest.main()

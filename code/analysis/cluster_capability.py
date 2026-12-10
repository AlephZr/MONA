#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
====================


Paper references:
- Main paper, "Intrinsic Capability Discovery via Dynamics"
  (LaTeX label ``sec:discovery``).
- Technical appendix, Algorithm ``alg:core_exp``, Phase 1.

The paper's reported path first constructs checkpoint-weighted task
trajectories, then builds a cosine-similarity graph using threshold ``tau``,
and finally applies Leiden community detection.  Alternative clustering and
visualization methods in this file support ablations and diagnostics.


    python capability_clustering.py --gradient_path [GRADIENT_PATH] --output_path [OUTPUT_DIR] 
                                   --umap_neighbors 15 --umap_min_dist 0.1
                                   --dbscan_eps 0.5 --dbscan_min_samples 5

    python capability_clustering.py --reduction_method pca_umap --clustering_method hdbscan
    
    python capability_clustering.py --auto_label --generate_features
"""

import argparse
import logging
import os
import sys
from typing import Dict, List, Literal, Tuple, Union, Optional, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from scipy.cluster.hierarchy import dendrogram, linkage
import json
import torch


parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from utils import prepare_task_groups, set_random_seed, GradientDataLoader, GradientDataProcessor


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    logger.warning("UMAP is not available. Install with 'pip install umap-learn'")

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    logger.warning("HDBSCAN is not available. Install with 'pip install hdbscan'")

try:
    import networkx as nx
    import community as community_louvain  # python-louvain
    NETWORKX_AVAILABLE = True
    LOUVAIN_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    LOUVAIN_AVAILABLE = False
    logger.warning("NetworkXpython-louvain.: pip install networkx python-louvain")

try:
    import leidenalg
    import igraph as ig
    LEIDEN_AVAILABLE = True
except ImportError:
    LEIDEN_AVAILABLE = False
    logger.warning("Leiden.: pip install leidenalg python-igraph")

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

def parse_args():
    """Implementation helper."""
    parser = argparse.ArgumentParser(description=' based on gradient data clustering analyzing ')
    
    
    parser.add_argument('--output_path', type=str, default="capability_analysis",
                        help=' saving analyzing result path ')
    parser.add_argument('--seed', type=int, default=42,
                        help=' random seed , for result reproducibility ')
    
    
    parser.add_argument('--ckpts', type=int, nargs='+', default=[1000],
                        help='Checkpoint numbers to analyze')
    parser.add_argument('--checkpoint_weights', type=float, nargs='+', default=None,
                        help='Weights for each checkpoint (if not provided, will use equal weights)')
    parser.add_argument('--analyze_ckpts', type=str, nargs='+', default=["weight"],
                        help='Specify which checkpoints to analyze. Use "weight" for weighted sum, '
                             'or checkpoint numbers for individual checkpoints')
    
    
    parser.add_argument('--target_task_names', type=str, nargs='+',
                        help='The name of the target tasks to analyze')
    parser.add_argument('--validation_gradient_path', type=str,
                        default="{} ckpt{}", help='The path to the validation gradient file')
    parser.add_argument('--original_gradient_dir', type=str, default=None,
                        help=' gradient file directory , default using validation_gradient_path directory ')
    
    
    parser.add_argument('--group_tasks', action='store_true',
                        help='Whether to group tasks with common prefixes')
    parser.add_argument('--task_groups_file', type=str, default="/path/to/datasets/MMT-Bench/MMT-Bench_VAL/VAL_category_mapping.json",
                        help='Path to a JSON file defining custom task groupings')
    
    
    parser.add_argument('--standardize', action='store_true',
                        help=' whether data processing ')
    parser.add_argument('--sample_ratio', type=float, default=1.0,
                        help=' task sampling ratio (0.0-1.0)')
    parser.add_argument('--fixed_samples', type=int, default=None,
                        help=' task sampling count ,sample_ratio')
    parser.add_argument('--balance_strategy', type=str, choices=['undersample', 'oversample', 'none'], default='none',
                        help='Strategy for handling class imbalance: undersample (reduce all to min size), '
                             'oversample (increase small classes with replacement), none (use as-is)')
    
    parser.add_argument('--processing_strategy', type=str,
                        choices=['direct', 'conservative_pca', 'pca', 'random_projection'],
                        default='direct',
                        help=' task processing ')
    parser.add_argument('--pca_components', type=float, default=0.95,
                        help='PCA count retain ratio ')
    
    
    parser.add_argument('--clustering_method', type=str, 
                        choices=['dbscan', 'hdbscan', 'kmeans', 'spherical_kmeans', 
                                'agglomerative', 'louvain', 'leiden', 'spectral'],
                        default='leiden',
                        help=' clustering ')
    parser.add_argument('--clustering_metric', type=str, 
                        choices=['euclidean', 'cosine'],
                        default='cosine',
                        help=' clustering ')
    
    
    parser.add_argument('--n_clusters', type=int, default=0,
                        help=' clustering count ,0 automatically ')
    
    
    parser.add_argument('--dbscan_eps', type=float, default=None,
                        help='DBSCANeps parameter , default automatically ')
    parser.add_argument('--dbscan_min_samples', type=int, default=None,
                        help='DBSCAN sample parameter , default automatically ')
    
    
    parser.add_argument('--hdbscan_min_cluster_size', type=int, default=None,
                        help='HDBSCAN parameter , default automatically ')
    parser.add_argument('--hdbscan_min_samples', type=int, default=None,
                        help='HDBSCAN sample parameter ')
    
    
    parser.add_argument('--similarity_threshold', type=float, default=0.1,
                        help=' clustering ,')
    parser.add_argument('--resolution', type=float, default=1.0,
                        help=' clustering parameter , (>1: , <1: )')
    
    
    parser.add_argument('--spectral_affinity', type=str, 
                        choices=['rbf', 'nearest_neighbors', 'polynomial', 'linear'],
                        default='rbf',
                        help=' clustering ')
    parser.add_argument('--spectral_gamma', type=float, default=1.0,
                        help='RBFgamma parameter ')
    parser.add_argument('--spectral_n_neighbors', type=int, default=10,
                        help=' count ')
    
    
    parser.add_argument('--reduction_method', type=str, 
                        choices=['umap', 'pca', 'tsne'],
                        default='umap',
                        help=' visualization ')

    
    args = parser.parse_args()
    
    
    # validate_args(args)
    
    return args

# def validate_args(args):


#     if args.reduction_method in ['umap', 'pca_umap'] and not UMAP_AVAILABLE:

#         sys.exit(1)
    

#     if args.clustering_method == 'hdbscan' and not HDBSCAN_AVAILABLE:

#         sys.exit(1)
    

#     if args.clustering_method == 'kmeans' and args.n_clusters == 0:




#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
class SphericalKMeans:
    """Implementation helper."""
    
    def __init__(self, n_clusters: int, random_state: int = 42, max_iter: int = 300, tol: float = 1e-6):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_iter = max_iter
        self.tol = tol
        self.cluster_centers_ = None
        self.labels_ = None
        
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Implementation helper."""
        
        X_normalized = normalize(X, norm='l2', axis=1)
        
        
        np.random.seed(self.random_state)
        n_samples = len(X_normalized)
        initial_indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        centers = X_normalized[initial_indices].copy()
        
        for iteration in range(self.max_iter):
            
            similarities = np.dot(X_normalized, centers.T)
            labels = np.argmax(similarities, axis=1)
            
            
            new_centers = np.zeros_like(centers)
            for k in range(self.n_clusters):
                cluster_mask = labels == k
                if np.sum(cluster_mask) > 0:
                    
                    cluster_mean = np.mean(X_normalized[cluster_mask], axis=0)
                    
                    new_centers[k] = normalize(cluster_mean.reshape(1, -1), norm='l2', axis=1)[0]
                else:
                    
                    random_idx = np.random.randint(n_samples)
                    new_centers[k] = X_normalized[random_idx]
            
            
            max_angular_change = 0
            for k in range(self.n_clusters):
                
                cosine_sim = np.clip(np.dot(centers[k], new_centers[k]), -1, 1)
                angular_change = np.arccos(cosine_sim)
                max_angular_change = max(max_angular_change, angular_change)
            
            if max_angular_change < self.tol:
                logger.debug(f"K-means{iteration+1}status{max_angular_change:.6f}")
                break
            
            centers = new_centers
        
        self.cluster_centers_ = centers
        self.labels_ = labels
        
        
        center_norms = np.linalg.norm(centers, axis=1)
        if not np.allclose(center_norms, 1.0, atol=1e-6):
            logger.warning(f"status{center_norms}")
        
        return labels
    
class GraphClusterer:
    """Build and partition the learning-dynamics-induced task graph.

    Paper reference: main-paper ``sec:discovery`` and Algorithm
    ``alg:core_exp`` Phase 1 (cosine edge threshold ``tau`` followed by Leiden
    community detection).
    """
    
    def __init__(self, similarity_threshold: float = 0.1, 
                 method: str = 'louvain',
                 resolution: float = 1.0,
                 random_state: int = 42):
        """Implementation helper."""
        self.similarity_threshold = similarity_threshold
        self.method = method
        self.resolution = resolution
        self.random_state = random_state
        
    def fit_predict(self, vectors: np.ndarray) -> np.ndarray:
        """Apply the paper's graph-construction and community-detection steps."""
        logger.info(f" starting clustering (: {self.method}status{self.similarity_threshold})")
        
        # ``sec:discovery``: connect task trajectories whose cosine similarity
        # is greater than the graph threshold tau.
        graph, similarities = self._build_similarity_graph(vectors)
        
        # ``sec:discovery``: each detected community is an intrinsic capability.
        communities = self._detect_communities(graph, similarities)
        
        
        labels = self._communities_to_labels(communities, len(vectors))
        
        n_clusters = len(set(communities.values()))
        logger.info(f" clustering completed : discover {n_clusters}status")
        
        return labels
    
    def _build_similarity_graph(self, vectors: np.ndarray) -> Tuple[Any, np.ndarray]:
        """Construct graph G from the cosine-threshold rule in ``sec:discovery``."""
        from sklearn.metrics.pairwise import cosine_similarity
        
        
        similarities = cosine_similarity(vectors)
        n_nodes = len(vectors)
        
        logger.info(f"status{n_nodes}status")
        
        if self.method == 'leiden' and LEIDEN_AVAILABLE:
            
            edges = []
            weights = []
            
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if similarities[i, j] > self.similarity_threshold:
                        edges.append((i, j))
                        weights.append(similarities[i, j])
            
            
            graph = ig.Graph()
            graph.add_vertices(n_nodes)
            graph.add_edges(edges)
            graph.es['weight'] = weights
            
            logger.info(f"igraph completed : {graph.vcount()}status{graph.ecount()}status")
            
        else:
            
            if not NETWORKX_AVAILABLE:
                raise ImportError("NetworkX, unable to clustering ")
            
            graph = nx.Graph()
            
            
            graph.add_nodes_from(range(n_nodes))
            
            
            edges_added = 0
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    if similarities[i, j] > self.similarity_threshold:
                        graph.add_edge(i, j, weight=similarities[i, j])
                        edges_added += 1
            
            logger.info(f"NetworkX completed : {graph.number_of_nodes()}status{edges_added}status")
        
        return graph, similarities
    
    def _detect_communities(self, graph: Any, similarities: np.ndarray) -> Dict[int, int]:
        """Implementation helper."""
        
        if self.method == 'leiden' and LEIDEN_AVAILABLE:
            return self._leiden_clustering(graph)
        elif self.method == 'louvain' and LOUVAIN_AVAILABLE:
            return self._louvain_clustering(graph)
        else:
            
            logger.warning(f"status{self.method}status")
            return self._connected_components_clustering(graph)
    
    def _louvain_clustering(self, graph: nx.Graph) -> Dict[int, int]:
        """Implementation helper."""
        logger.info(" using Louvain")
        
        
        partition = community_louvain.best_partition(
            graph, 
            weight='weight',
            resolution=self.resolution,
            random_state=self.random_state
        )
        
        n_communities = len(set(partition.values()))
        logger.info(f"Louvain completed : discover {n_communities}status")
        
        return partition
    
    def _leiden_clustering(self, graph: ig.Graph) -> Dict[int, int]:
        """Apply the Leiden operator reported in ``sec:discovery``."""
        logger.info(" using Leiden")
        
        
        partition = leidenalg.find_partition(
            graph, 
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=self.resolution,
            seed=self.random_state,
            weights='weight'
        )
        
        
        communities = {}
        for i, community_id in enumerate(partition.membership):
            communities[i] = community_id
        
        n_communities = len(set(partition.membership))
        logger.info(f"Leiden completed : discover {n_communities}status")
        
        return communities
    
    def _connected_components_clustering(self, graph) -> Dict[int, int]:
        """Implementation helper."""
        logger.info(" using clustering ")
        
        if isinstance(graph, nx.Graph):
            components = list(nx.connected_components(graph))
        else:  # igraph
            components = graph.components()
        
        
        communities = {}
        for community_id, component in enumerate(components):
            for node in component:
                communities[node] = community_id
        
        
        for node in range(graph.vcount() if hasattr(graph, 'vcount') else graph.number_of_nodes()):
            if node not in communities:
                communities[node] = len(components)  
        
        return communities
    
    def _communities_to_labels(self, communities: Dict[int, int], n_samples: int) -> np.ndarray:
        """Implementation helper."""
        labels = np.zeros(n_samples, dtype=int)
        
        for node, community_id in communities.items():
            labels[node] = community_id
        
        return labels


#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

class ClusterQualityEvaluator:
    """Implementation helper."""
    
    def __init__(self):
        self.metrics = {}
    
    def evaluate_clustering(self, 
                          data: np.ndarray, 
                          labels: np.ndarray, 
                          original_data: Optional[np.ndarray] = None) -> Dict:
        """Implementation helper."""
        logger.info(" starting clustering ...")
        
        
        valid_mask = labels >= 0
        valid_data = data[valid_mask]
        valid_labels = labels[valid_mask]
        
        n_clusters = len(np.unique(valid_labels))
        n_noise = np.sum(labels == -1)
        
        results = {
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'noise_ratio': n_noise / len(labels) if len(labels) > 0 else 0
        }
        
        
        if n_clusters < 2 or len(valid_data) < 2:
            logger.warning(" count data ,")
            return results
        
        
        try:
            results['silhouette_score'] = silhouette_score(valid_data, valid_labels)
            logger.info(f"status{results['silhouette_score']:.4f}")
        except Exception as e:
            logger.warning(f" computing failed : {e}")
            results['silhouette_score'] = None
        
        
        try:
            from sklearn.metrics import calinski_harabasz_score
            results['calinski_harabasz_score'] = calinski_harabasz_score(valid_data, valid_labels)
            logger.info(f"Calinski-Harabasz: {results['calinski_harabasz_score']:.4f}")
        except Exception as e:
            logger.warning(f" computing Calinski-Harabasz failed : {e}")
            results['calinski_harabasz_score'] = None
        
        
        try:
            from sklearn.metrics import davies_bouldin_score
            results['davies_bouldin_score'] = davies_bouldin_score(valid_data, valid_labels)
            logger.info(f"Davies-Bouldin: {results['davies_bouldin_score']:.4f}")
        except Exception as e:
            logger.warning(f" computing Davies-Bouldin failed : {e}")
            results['davies_bouldin_score'] = None
        
        
        try:
            intra_distances, inter_distances = self._compute_intra_inter_distances(valid_data, valid_labels)
            results['avg_intra_cluster_distance'] = np.mean(intra_distances)
            results['avg_inter_cluster_distance'] = np.mean(inter_distances)
            results['separation_ratio'] = results['avg_inter_cluster_distance'] / results['avg_intra_cluster_distance']
            logger.info(f"status{results['avg_intra_cluster_distance']:.4f}")
            logger.info(f"status{results['avg_inter_cluster_distance']:.4f}")
            logger.info(f"status{results['separation_ratio']:.4f}")
        except Exception as e:
            logger.warning(f" computing failed : {e}")
        
        
        cluster_sizes = []
        for cluster_id in np.unique(valid_labels):
            cluster_size = np.sum(valid_labels == cluster_id)
            cluster_sizes.append(cluster_size)
        
        results['cluster_sizes'] = cluster_sizes
        results['avg_cluster_size'] = np.mean(cluster_sizes)
        results['std_cluster_size'] = np.std(cluster_sizes)
        results['size_balance_ratio'] = np.min(cluster_sizes) / np.max(cluster_sizes) if cluster_sizes else 0
        
        logger.info(f" distribution : {cluster_sizes}")
        logger.info(f"status{results['size_balance_ratio']:.4f}")
        
        
        # if original_data is not None:
        #     try:
        #         results['dimensionality_preservation'] = self._evaluate_dimensionality_preservation(
        #             original_data[valid_mask], valid_data, valid_labels
        #         )
        
        #     except Exception as e:
        
        
        return results
    
    def _compute_intra_inter_distances(self, data: np.ndarray, labels: np.ndarray) -> Tuple[List[float], List[float]]:
        """Implementation helper."""
        from sklearn.metrics.pairwise import euclidean_distances
        
        unique_labels = np.unique(labels)
        intra_distances = []
        inter_distances = []
        
        
        for label in unique_labels:
            cluster_mask = labels == label
            cluster_data = data[cluster_mask]
            
            if len(cluster_data) > 1:
                distances = euclidean_distances(cluster_data)
                
                upper_tri_indices = np.triu_indices_from(distances, k=1)
                intra_distances.extend(distances[upper_tri_indices])
        
        
        for i, label1 in enumerate(unique_labels):
            for label2 in unique_labels[i+1:]:
                cluster1_data = data[labels == label1]
                cluster2_data = data[labels == label2]
                
                
                distances = euclidean_distances(cluster1_data, cluster2_data)
                inter_distances.extend(distances.flatten())
        
        return intra_distances, inter_distances
    
    def _evaluate_dimensionality_preservation(self, 
                                            original_data: np.ndarray, 
                                            reduced_data: np.ndarray, 
                                            labels: np.ndarray) -> float:
        """Implementation helper."""
        from sklearn.metrics.pairwise import euclidean_distances
        from scipy.stats import spearmanr
        
        
        if len(original_data) > 1000:
            indices = np.random.choice(len(original_data), 1000, replace=False)
            orig_sample = original_data[indices]
            reduced_sample = reduced_data[indices]
        else:
            orig_sample = original_data
            reduced_sample = reduced_data
        
        
        orig_distances = euclidean_distances(orig_sample)
        reduced_distances = euclidean_distances(reduced_sample)
        
        
        orig_flat = orig_distances[np.triu_indices_from(orig_distances, k=1)]
        reduced_flat = reduced_distances[np.triu_indices_from(reduced_distances, k=1)]
        
        correlation, _ = spearmanr(orig_flat, reduced_flat)
        return correlation if not np.isnan(correlation) else 0.0
    
    def generate_quality_report(self, results: Dict, output_path: str = None) -> str:
        """Implementation helper."""
        report_lines = [
            "=== clustering ===",
            "",
            f" count : {results.get('n_clusters', 'N/A')}",
            f" count : {results.get('n_noise_points', 'N/A')}",
            f"status{results.get('noise_ratio', 'N/A'):.4f}",
            "",
            "Implementation detail.",
            f"status{results.get('silhouette_score', 'N/A')}",
            f" Calinski-Harabasz: {results.get('calinski_harabasz_score', 'N/A')}",
            f" Davies-Bouldin: {results.get('davies_bouldin_score', 'N/A')}",
            "",
            "Implementation detail.",
            f"status{results.get('avg_intra_cluster_distance', 'N/A')}",
            f"status{results.get('avg_inter_cluster_distance', 'N/A')}",
            f"status{results.get('separation_ratio', 'N/A')}",
            "",
            " distribution :",
            f"status{results.get('cluster_sizes', 'N/A')}",
            f"status{results.get('avg_cluster_size', 'N/A')}",
            f"status{results.get('size_balance_ratio', 'N/A')}",
        ]
        
        if 'dimensionality_preservation' in results:
            report_lines.extend([
                "",
                f"status{results['dimensionality_preservation']:.4f}"
            ])
        
        report = "\n".join(report_lines)
        
        if output_path:
            report_file = os.path.join(output_path, 'clustering_quality_report.txt')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            logger.info(f" saving : {report_file}")
        
        return report

class ClusterStabilityEvaluator:
    """Implementation helper."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        
    def evaluate_stability(self, 
                          data: np.ndarray,
                          clustering_method: str,
                          n_runs: int = 5,
                          subsample_ratio: float = 0.8,
                          **clustering_kwargs) -> Dict:
        """Implementation helper."""
        logger.info(f" starting : {clustering_method}, {n_runs}status")
        
        
        data = data.astype(np.float64)
        n_samples = len(data)
        subsample_size = int(n_samples * subsample_ratio)
        
        
        all_labels = []
        all_indices = []
        
        for run in range(n_runs):
            try:
                
                np.random.seed(self.random_state + run)
                indices = np.random.choice(n_samples, subsample_size, replace=False)
                subset_data = data[indices]
                
                
                labels = self._run_clustering(subset_data, clustering_method, **clustering_kwargs)
                
                all_labels.append(labels)
                all_indices.append(indices)
                
                logger.debug(f"status{run+1}status{len(np.unique(labels[labels >= 0]))}status")
                
            except Exception as e:
                logger.warning(f"status{run+1} failed : {e}")
                continue
        
        if len(all_labels) < 2:
            return {'error': 'Implementation detail.'}
        
        
        stability_scores = self._compute_stability_scores(all_labels, all_indices)
        
        
        stability_scores.update({
            'method': clustering_method,
            'n_runs_successful': len(all_labels),
            'subsample_ratio': subsample_ratio,
            'cluster_counts': [len(np.unique(labels[labels >= 0])) for labels in all_labels]
        })
        
        
        logger.info(f" completed :")
        logger.info(f" ARI: {stability_scores.get('mean_ari', 0):.3f}")
        logger.info(f" count : {stability_scores.get('cluster_count_std', 0):.1f}")
        
        return stability_scores
    
    def _run_clustering(self, data: np.ndarray, method: str, **kwargs) -> np.ndarray:
        """Implementation helper."""
        return TaskRepresentationAnalyzer._perform_clustering(
            data, method=method, **kwargs
        )
    
    def _compute_stability_scores(self, all_labels: List[np.ndarray], 
                                 all_indices: List[np.ndarray]) -> Dict:
        """Implementation helper."""
        from sklearn.metrics import adjusted_rand_score
        
        
        ari_scores = []
        n_runs = len(all_labels)
        
        for i in range(n_runs):
            for j in range(i+1, n_runs):
                
                common_indices = np.intersect1d(all_indices[i], all_indices[j])
                
                if len(common_indices) < 2:
                    continue
                
                
                mask_i = np.isin(all_indices[i], common_indices)
                mask_j = np.isin(all_indices[j], common_indices)
                
                labels_i = all_labels[i][mask_i]
                labels_j = all_labels[j][mask_j]
                
                
                ari = adjusted_rand_score(labels_i, labels_j)
                ari_scores.append(ari)
        
        
        cluster_counts = [len(np.unique(labels[labels >= 0])) for labels in all_labels]
        
        return {
            'mean_ari': np.mean(ari_scores) if ari_scores else 0,
            'std_ari': np.std(ari_scores) if ari_scores else 0,
            'cluster_count_mean': np.mean(cluster_counts),
            'cluster_count_std': np.std(cluster_counts),
            'ari_scores': ari_scores
        }
    
    def generate_stability_report(self, stability_results: Dict, output_path: str = None) -> str:
        """Implementation helper."""
        if 'error' in stability_results:
            return f" failed : {stability_results['error']}"
        
        report_lines = [
            "=== clustering ===",
            "",
            f" clustering : {stability_results.get('method', 'N/A')}",
            f" succeeded : {stability_results.get('n_runs_successful', 'N/A')}",
            "",
            "Implementation detail.",
            f" ARI: {stability_results.get('mean_ari', 'N/A'):.4f} ± {stability_results.get('std_ari', 'N/A'):.4f}",
            f"status{stability_results.get('cluster_count_mean', 'N/A'):.1f} ± {stability_results.get('cluster_count_std', 'N/A'):.1f}",
            "",
            "Implementation detail.",
            " ARI > 0.7: ",
            " ARI 0.5-0.7: ", 
            " ARI < 0.5: ",
            "",
            f"status{stability_results.get('cluster_counts', 'N/A')}"
        ]
        
        report = "\n".join(report_lines)
        
        if output_path:
            report_file = os.path.join(output_path, 'stability_report.txt')
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            logger.info(f" saving : {report_file}")
        
        return report

def prepare_stability_params(args):
    """Implementation helper."""
    stability_kwargs = {'random_state': args.seed}
    
    if args.clustering_method in ['kmeans', 'spherical_kmeans', 'agglomerative', 'spectral']:
        stability_kwargs['n_clusters'] = args.n_clusters
        
        
        if args.clustering_method == 'spectral':
            stability_kwargs.update({
                'spectral_affinity': getattr(args, 'spectral_affinity', 'rbf'),
                'spectral_gamma': getattr(args, 'spectral_gamma', 1.0),
                'spectral_n_neighbors': getattr(args, 'spectral_n_neighbors', 10),
            })
    elif args.clustering_method == 'dbscan':
        stability_kwargs.update({
            'eps': args.dbscan_eps or 0.3,
            'min_samples': args.dbscan_min_samples or 2,
        })
    elif args.clustering_method == 'hdbscan':
        stability_kwargs.update({
            'min_cluster_size': args.hdbscan_min_cluster_size or 3,
            'min_samples': args.hdbscan_min_samples,
        })
    elif args.clustering_method in ['louvain', 'leiden']:
        stability_kwargs.update({
            'similarity_threshold': args.similarity_threshold,
            'resolution': args.resolution,
        })

    return stability_kwargs

def compare_clustering_with_ground_truth(predicted_clustering: Dict[str, List[str]], 
                                       ground_truth_file: str, 
                                       output_path: str) -> Dict:
    """Implementation helper."""
    logger.info(" clustering result grouping ...")
    
    def _load_ground_truth():
        """Implementation helper."""
        try:
            with open(ground_truth_file, 'r', encoding='utf-8') as f:
                ground_truth = json.load(f)
            logger.info(f" loading {len(ground_truth)} grouping ")
            return ground_truth
        except Exception as e:
            logger.error(f" loading grouping failed : {e}")
            return {}
    
    def _build_task_mappings(ground_truth):
        """Implementation helper."""
        task_to_gt_group = {}  
        task_to_pred_cluster = {}  
        
        
        for group_name, tasks in ground_truth.items():
            for task in tasks:
                task_to_gt_group[task] = group_name
        
        
        for cluster_name, tasks in predicted_clustering.items():
            for task in tasks:
                task_to_pred_cluster[task] = cluster_name
        
        return task_to_gt_group, task_to_pred_cluster
    
    def _get_common_tasks_and_labels(task_to_gt_group, task_to_pred_cluster):
        """Implementation helper."""
        gt_tasks = set(task_to_gt_group.keys())
        pred_tasks = set(task_to_pred_cluster.keys())
        common_tasks = gt_tasks & pred_tasks
        
        logger.info(f" grouping task : {len(gt_tasks)}")
        logger.info(f" clustering task : {len(pred_tasks)}")
        logger.info(f" task : {len(common_tasks)}")
        
        if not common_tasks:
            logger.error(" task , unable to ")
            return None, None, None
        
        
        gt_groups = sorted(list(set(task_to_gt_group[task] for task in common_tasks)))
        pred_clusters = sorted(list(set(task_to_pred_cluster[task] for task in common_tasks)))
        
        logger.info(f" grouping : {gt_groups}")
        logger.info(f"status{pred_clusters}")
        
        return common_tasks, gt_groups, pred_clusters
    
    def _build_confusion_matrix(common_tasks, gt_groups, pred_clusters, 
                               task_to_gt_group, task_to_pred_cluster):
        """Implementation helper."""
        confusion_matrix = np.zeros((len(pred_clusters), len(gt_groups)), dtype=int)
        
        for task in common_tasks:
            gt_group = task_to_gt_group[task]
            pred_cluster = task_to_pred_cluster[task]
            
            gt_idx = gt_groups.index(gt_group)
            pred_idx = pred_clusters.index(pred_cluster)
            
            confusion_matrix[pred_idx, gt_idx] += 1
        
        return confusion_matrix
    
    def _compute_ratio_matrices(confusion_matrix):
        """Implementation helper."""
        
        cluster_in_group_ratio = confusion_matrix.astype(float)
        row_sums = cluster_in_group_ratio.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  
        cluster_in_group_ratio = cluster_in_group_ratio / row_sums
        
        
        group_in_cluster_ratio = confusion_matrix.astype(float)
        col_sums = group_in_cluster_ratio.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1  
        group_in_cluster_ratio = group_in_cluster_ratio / col_sums
        
        return cluster_in_group_ratio, group_in_cluster_ratio
    
    def _calculate_metrics(confusion_matrix, cluster_in_group_ratio, group_in_cluster_ratio):
        """Implementation helper."""
        total_tasks = len([task for tasks in predicted_clustering.values() for task in tasks])
        
        
        cluster_purities = np.max(cluster_in_group_ratio, axis=1)
        avg_cluster_purity = np.mean(cluster_purities)
        
        group_coverages = np.max(group_in_cluster_ratio, axis=0)
        avg_group_coverage = np.mean(group_coverages)
        
        return {
            'avg_cluster_purity': avg_cluster_purity,
            'avg_group_coverage': avg_group_coverage,
            'cluster_purities': cluster_purities,
            'group_coverages': group_coverages
        }
    
    def _generate_comparison_heatmaps(confusion_matrix, cluster_in_group_ratio, 
                                    group_in_cluster_ratio, gt_groups, pred_clusters):
        """Implementation helper."""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        
        max_label_length = 15
        gt_groups_short = [label[:max_label_length] + '...' if len(label) > max_label_length else label 
                           for label in gt_groups]
        pred_clusters_short = [label[:max_label_length] + '...' if len(label) > max_label_length else label 
                               for label in pred_clusters]
        
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle('Clustering vs Ground Truth Comparison', fontsize=16, fontweight='bold')
        
        
        ax1 = axes[0, 0]
        sns.heatmap(confusion_matrix, 
                    annot=True, fmt='d',
                    xticklabels=gt_groups_short,
                    yticklabels=pred_clusters_short,
                    cmap='Blues', ax=ax1)
        ax1.set_title('Confusion Matrix (Task Counts)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Ground Truth Groups')
        ax1.set_ylabel('Predicted Clusters')
        
        
        ax2 = axes[0, 1]
        sns.heatmap(cluster_in_group_ratio, 
                    annot=True, fmt='.2f',
                    xticklabels=gt_groups_short,
                    yticklabels=pred_clusters_short,
                    cmap='Reds', vmin=0, vmax=1, ax=ax2)
        ax2.set_title('Cluster Purity\n(How each predicted cluster distributes across GT groups)', 
                      fontsize=14, fontweight='bold')
        ax2.set_xlabel('Ground Truth Groups')
        ax2.set_ylabel('Predicted Clusters')
        
        
        ax3 = axes[1, 0]
        sns.heatmap(group_in_cluster_ratio, 
                    annot=True, fmt='.2f',
                    xticklabels=gt_groups_short,
                    yticklabels=pred_clusters_short,
                    cmap='Greens', vmin=0, vmax=1, ax=ax3)
        ax3.set_title('Group Coverage\n(How each GT group distributes across predicted clusters)', 
                      fontsize=14, fontweight='bold')
        ax3.set_xlabel('Ground Truth Groups')
        ax3.set_ylabel('Predicted Clusters')
        
        
        ax4 = axes[1, 1]
        total_tasks = confusion_matrix.sum()
        normalized_confusion = confusion_matrix / total_tasks if total_tasks > 0 else confusion_matrix
        
        sns.heatmap(normalized_confusion, 
                    annot=True, fmt='.3f',
                    xticklabels=gt_groups_short,
                    yticklabels=pred_clusters_short,
                    cmap='Purples', ax=ax4)
        ax4.set_title('Normalized Confusion Matrix\n(Proportion of total tasks)', 
                      fontsize=14, fontweight='bold')
        ax4.set_xlabel('Ground Truth Groups')
        ax4.set_ylabel('Predicted Clusters')
        
        plt.tight_layout()
        
        
        heatmap_path = os.path.join(output_path, 'clustering_comparison_heatmaps.png')
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        logger.info(f" saving : {heatmap_path}")
        plt.show()
        
        
        _generate_individual_heatmaps()
    
    def _generate_individual_heatmaps():
        """Implementation helper."""
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        
        n_groups = len(gt_groups)
        n_clusters = len(pred_clusters)
        width = max(12, n_groups * 0.8)
        height = max(8, n_clusters * 0.6)
        
        gt_groups_short = [label[:15] + '...' if len(label) > 15 else label for label in gt_groups]
        pred_clusters_short = [label[:15] + '...' if len(label) > 15 else label for label in pred_clusters]
        
        
        plt.figure(figsize=(width, height))
        sns.heatmap(cluster_in_group_ratio, 
                    annot=True, fmt='.2f',
                    xticklabels=gt_groups_short,
                    yticklabels=pred_clusters_short,
                    cmap='Reds', vmin=0, vmax=1,
                    cbar_kws={'label': 'Proportion'})
        
        plt.title('Cluster Purity: How each predicted cluster distributes across ground truth groups', 
                  fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Ground Truth Groups', fontsize=14)
        plt.ylabel('Predicted Clusters', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        purity_path = os.path.join(output_path, 'cluster_purity_heatmap.png')
        plt.savefig(purity_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        
        plt.figure(figsize=(width, height))
        sns.heatmap(group_in_cluster_ratio, 
                    annot=True, fmt='.2f',
                    xticklabels=gt_groups_short,
                    yticklabels=pred_clusters_short,
                    cmap='Greens', vmin=0, vmax=1,
                    cbar_kws={'label': 'Proportion'})
        
        plt.title('Group Coverage: How each ground truth group distributes across predicted clusters', 
                  fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Ground Truth Groups', fontsize=14)
        plt.ylabel('Predicted Clusters', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        coverage_path = os.path.join(output_path, 'group_coverage_heatmap.png')
        plt.savefig(coverage_path, dpi=300, bbox_inches='tight')
        plt.show()

        
        np.savez(
            os.path.join(output_path, 'group_cluster_heatmap_data.npz'),
            gt_groups=np.array(gt_groups),
            pred_clusters=np.array(pred_clusters),
            group_in_cluster_ratio=group_in_cluster_ratio
        )
        
        logger.info(f" saving : {purity_path}")
        logger.info(f" grouping saving : {coverage_path}")
    
    def _generate_text_report(metrics, gt_groups, pred_clusters, common_tasks):
        """Implementation helper."""
        report_lines = [
            "=== clustering analyzing ===",
            "",
            f" grouping : {len(gt_groups)}",
            f"status{len(pred_clusters)}",
            f" task : {len(common_tasks)}",
            "",
            f"status{metrics['avg_cluster_purity']:.1%}",
            f" grouping : {metrics['avg_group_coverage']:.1%}",
            "",
            " analyzing :"
        ]
        
        for i, (cluster, purity) in enumerate(zip(pred_clusters, metrics['cluster_purities'])):
            best_group_idx = np.argmax(cluster_in_group_ratio[i])
            best_group = gt_groups[best_group_idx]
            count = confusion_matrix[i, best_group_idx]
            total_in_cluster = confusion_matrix[i].sum()
            
            report_lines.append(
                f"  {cluster}: {purity:.1%}status"
                f"status{best_group}, {count}/{total_in_cluster} task )"
            )
        
        report_lines.extend([
            "",
            " grouping analyzing :"
        ])
        
        for j, (group, coverage) in enumerate(zip(gt_groups, metrics['group_coverages'])):
            best_cluster_idx = np.argmax(group_in_cluster_ratio[:, j])
            best_cluster = pred_clusters[best_cluster_idx]
            count = confusion_matrix[best_cluster_idx, j]
            total_in_group = confusion_matrix[:, j].sum()
            
            report_lines.append(
                f"  {group}: {coverage:.1%}status"
                f"status{best_cluster}status{count}/{total_in_group} task )"
            )
        
        return "\n".join(report_lines)
    
    def _save_results(results, report):
        """Implementation helper."""
        
        comparison_file = os.path.join(output_path, 'clustering_overlap_comparison.json')
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        
        report_file = os.path.join(output_path, 'overlap_report.txt')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f" analyzing result saving : {comparison_file}")
        logger.info(f" analyzing saving : {report_file}")
    
    
    
    
    ground_truth = _load_ground_truth()
    if not ground_truth:
        return {}
    
    
    task_to_gt_group, task_to_pred_cluster = _build_task_mappings(ground_truth)
    
    
    result = _get_common_tasks_and_labels(task_to_gt_group, task_to_pred_cluster)
    if result[0] is None:
        return {}
    common_tasks, gt_groups, pred_clusters = result
    
    
    confusion_matrix = _build_confusion_matrix(
        common_tasks, gt_groups, pred_clusters, 
        task_to_gt_group, task_to_pred_cluster
    )
    
    
    cluster_in_group_ratio, group_in_cluster_ratio = _compute_ratio_matrices(confusion_matrix)
    
    
    metrics = _calculate_metrics(confusion_matrix, cluster_in_group_ratio, group_in_cluster_ratio)
    
    
    _generate_comparison_heatmaps(
        confusion_matrix, cluster_in_group_ratio, group_in_cluster_ratio, 
        gt_groups, pred_clusters
    )
    
    
    results = {
        ' basic ': {
            ' grouping ': len(gt_groups),
            'Implementation detail.': len(pred_clusters),
            ' task ': len(common_tasks),
            ' grouping ': gt_groups,
            'Implementation detail.': pred_clusters
        },
        'Implementation detail.': confusion_matrix.tolist(),
        ' grouping ': cluster_in_group_ratio.tolist(),
        ' grouping ': group_in_cluster_ratio.tolist(),
        'Implementation detail.': {
            'Implementation detail.': round(metrics['avg_cluster_purity'], 3),
            ' grouping ': round(metrics['avg_group_coverage'], 3),
            ' distribution ': [round(p, 3) for p in metrics['cluster_purities']],
            ' grouping distribution ': [round(c, 3) for c in metrics['group_coverages']]
        }
    }
    
    
    report = _generate_text_report(metrics, gt_groups, pred_clusters, common_tasks)
    
    
    _save_results(results, report)
    
    
    print(report)
    
    return results

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

class TaskClusterVisualizer:
    """Task clustering visualizer
    
    Specialized for task representation vectors and clustering results visualization
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 300):
        """Initialize visualizer
        
        Args:
            figsize: Figure size
            dpi: Figure resolution
        """
        self.figsize = figsize
        self.dpi = dpi
        
        # Set matplotlib style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 🔧 Set font to avoid Chinese character warnings
        plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False
    
    def visualize_task_representations(self, 
                                     task_vectors: np.ndarray, 
                                     task_names: List[str],
                                     cluster_labels: Optional[np.ndarray] = None,
                                     output_path: str = None,
                                     method: str = 'umap',
                                     title: str = None,
                                     show_task_names: bool = False,
                                     max_tasks_to_label: int = 20) -> None:
        """Visualize task representation vectors"""
        logger.info(f"Using {method} method to visualize task representation vectors")
        
        # Reduce dimensions to 2D for visualization
        vectors_2d = self._reduce_dimensions(task_vectors, method, len(task_names))
        
        # Create visualization
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if cluster_labels is not None:
            self._plot_with_clusters(ax, vectors_2d, task_names, cluster_labels, 
                                   show_task_names, max_tasks_to_label)
        else:
            self._plot_without_clusters(ax, vectors_2d, task_names, 
                                      show_task_names, max_tasks_to_label)
        
        # Set title and labels (English only)
        title = title or f'Task Representation Clustering Visualization ({method.upper()})'
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel(f'{method.upper()} Dimension 1', fontsize=12)
        ax.set_ylabel(f'{method.upper()} Dimension 2', fontsize=12)
        
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save figure
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            save_path = os.path.join(output_path, f'task_representations_{method}.png')
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Visualization saved to: {save_path}")

            
            assert task_vectors.shape[0] == len(task_names), "task_vectorstask_names"
            if cluster_labels is not None:
                assert task_vectors.shape[0] == len(cluster_labels), "Implementation detail."
            N, D = task_vectors.shape
            
            max_name_len = max((len(n) for n in task_names), default=1)
            name_dtype = f'U{max(16, max_name_len)}'
            
            labels_arr = (cluster_labels if cluster_labels is not None 
                          else np.full(N, -1, dtype=np.int32)).astype(np.int32, copy=False)
            
            struct_dtype = np.dtype([
                ('task_name', name_dtype),
                ('cluster_label', np.int32),
                ('vector', task_vectors.dtype, (D,))
            ])
            structured = np.empty(N, dtype=struct_dtype)
            structured['task_name'] = np.asarray(task_names, dtype=name_dtype)
            structured['cluster_label'] = labels_arr
            structured['vector'] = task_vectors  
            struct_path = os.path.join(output_path, f'task_repr_struct.npy')
            np.save(struct_path, structured)
            logger.info(f"Task representations saved (structured .npy) to: {struct_path}")
        
        plt.show()
    
    def visualize_similarity_matrix(self, 
                                   similarity_matrix: np.ndarray, 
                                   task_names: List[str],
                                   output_path: str = None,
                                   title: str = "Task Similarity Matrix",
                                   max_labels: int = 30) -> None:
        """Visualize task similarity matrix"""
        logger.info("Generating task similarity matrix heatmap")
        
        # Sample tasks if too many
        n_tasks = len(task_names)
        if n_tasks > max_labels:
            step = n_tasks // max_labels
            indices = list(range(0, n_tasks, step))[:max_labels]
            
            sampled_matrix = similarity_matrix[np.ix_(indices, indices)]
            sampled_names = [task_names[i] for i in indices]
            
            logger.info(f"Too many tasks ({n_tasks}), sampling {len(sampled_names)} representative tasks")
        else:
            sampled_matrix = similarity_matrix
            sampled_names = task_names
        
        fig, ax = plt.subplots(figsize=(min(15, len(sampled_names) * 0.6), 
                                       min(12, len(sampled_names) * 0.5)))
        
        # Create heatmap
        sns.heatmap(sampled_matrix, 
                   annot=len(sampled_names) <= 15,  # Show values only for small matrices
                   fmt='.2f',
                   xticklabels=[name[:20] for name in sampled_names],  # Truncate long names
                   yticklabels=[name[:20] for name in sampled_names],
                   cmap='coolwarm',
                   center=0.5,
                   ax=ax)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            save_path = os.path.join(output_path, 'similarity_matrix.png')
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Similarity matrix plot saved to: {save_path}")
        
        plt.show()
    
    def visualize_cluster_statistics(self, 
                                   cluster_stats: Dict,
                                   output_path: str = None) -> None:
        """Visualize clustering statistics"""
        logger.info("Generating cluster statistics visualization")
        
        # Prepare data
        cluster_ids = []
        cluster_sizes = []
        cluster_examples = []
        
        for cluster_id, stats in cluster_stats.items():
            if cluster_id != -1:  # Exclude noise points
                cluster_ids.append(f"Cluster {cluster_id}")
                cluster_sizes.append(stats['size'])
                
                # Get first 3 tasks as examples
                example_tasks = stats['task_names'][:3]
                if len(stats['task_names']) > 3:
                    example_str = f"{', '.join(example_tasks)} ..."
                else:
                    example_str = ', '.join(example_tasks)
                cluster_examples.append(example_str)
        
        if not cluster_sizes:
            logger.warning("No valid clustering data for visualization")
            return
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # 1. Cluster size bar chart with example tasks
        bars = ax1.bar(cluster_ids, cluster_sizes, alpha=0.7, color='skyblue')
        ax1.set_title('Cluster Sizes and Representative Tasks', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Tasks')
        ax1.set_xlabel('Clusters')
        
        # Show values and examples on bars
        for i, (bar, size, examples) in enumerate(zip(bars, cluster_sizes, cluster_examples)):
            height = bar.get_height()
            # Show count
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(cluster_sizes) * 0.01,
                    str(size), ha='center', va='bottom', fontweight='bold')
            
            # Show example tasks below x-axis (rotated)
            ax1.text(bar.get_x() + bar.get_width()/2., -max(cluster_sizes) * 0.1,
                    examples, ha='center', va='top', fontsize=8, 
                    rotation=45, style='italic')
        
        # Adjust y-axis range to accommodate labels
        ax1.set_ylim(-max(cluster_sizes) * 0.2, max(cluster_sizes) * 1.1)
        
        # 2. Cluster size distribution pie chart
        colors = plt.cm.Set3(np.linspace(0, 1, len(cluster_sizes)))
        wedges, texts, autotexts = ax2.pie(cluster_sizes, labels=cluster_ids, 
                                         autopct='%1.1f%%', startangle=90,
                                         colors=colors)
        ax2.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
        
        # Adjust font sizes
        for text in texts:
            text.set_fontsize(10)
        for autotext in autotexts:
            autotext.set_fontsize(9)
            autotext.set_fontweight('bold')
        
        plt.tight_layout()
        
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            save_path = os.path.join(output_path, 'cluster_statistics.png')
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            logger.info(f"Cluster statistics plot saved to: {save_path}")
        
        plt.show()
    
    def _reduce_dimensions(self, data: np.ndarray, method: str, n_samples: int) -> np.ndarray:
        """Reduce dimensions to 2D"""
        if method == 'umap' and UMAP_AVAILABLE:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
            return reducer.fit_transform(data)
        elif method == 'tsne':
            from sklearn.manifold import TSNE
            perplexity = min(30, n_samples - 1)
            reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            return reducer.fit_transform(data)
        else:  # PCA
            pca = PCA(n_components=2, random_state=42)
            return pca.fit_transform(data)
    
    def _plot_with_clusters(self, ax, vectors_2d: np.ndarray, task_names: List[str], 
                          cluster_labels: np.ndarray, show_task_names: bool = False,
                          max_tasks_to_label: int = 20) -> None:
        """Plot scatter plot with cluster labels"""
        unique_labels = np.unique(cluster_labels)
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
        
        # Plot each cluster
        for i, label in enumerate(unique_labels):
            mask = cluster_labels == label
            cluster_points = vectors_2d[mask]
            
            if label == -1:  # Noise points
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                          c='black', marker='x', s=100, alpha=0.7, 
                          label=f'Noise ({np.sum(mask)})')
            else:
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                          c=[colors[i]], s=150, alpha=0.7, 
                          label=f'Cluster {label} ({np.sum(mask)})')
                
                # Annotate cluster center with ID and description
                centroid = np.mean(cluster_points, axis=0)
                
                # Get cluster task examples
                cluster_task_names = [task_names[j] for j in range(len(task_names)) if mask[j]]
                
                # Extract common features as cluster label
                cluster_description = self._get_cluster_description(cluster_task_names)
                
                ax.annotate(f'C{label}\n{cluster_description}', 
                           centroid, 
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i], alpha=0.7),
                           fontsize=10, fontweight='bold', ha='center')
        
        # Only show individual task names when task count is small
        if show_task_names and len(task_names) <= max_tasks_to_label:
            for i, task_name in enumerate(task_names):
                ax.annotate(task_name[:15], (vectors_2d[i, 0], vectors_2d[i, 1]), 
                           xytext=(3, 3), textcoords='offset points', 
                           fontsize=6, alpha=0.6)
        
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    def _plot_without_clusters(self, ax, vectors_2d: np.ndarray, task_names: List[str],
                             show_task_names: bool = False, max_tasks_to_label: int = 20) -> None:
        """Plot scatter plot without cluster labels"""
        ax.scatter(vectors_2d[:, 0], vectors_2d[:, 1], s=150, alpha=0.7, color='skyblue')
        
        # Only show task names when task count is small
        if show_task_names and len(task_names) <= max_tasks_to_label:
            for i, task_name in enumerate(task_names):
                ax.annotate(task_name[:15], (vectors_2d[i, 0], vectors_2d[i, 1]), 
                           xytext=(5, 5), textcoords='offset points', 
                           fontsize=8, alpha=0.8)
    
    def _get_cluster_description(self, task_names: List[str], max_length: int = 20) -> str:
        """Generate cluster description label (English only)"""
        if not task_names:
            return "Empty"
        
        # Method 1: Find common prefix
        if len(task_names) > 1:
            common_prefix = self._find_common_prefix(task_names)
            if len(common_prefix) > 3:
                return common_prefix[:max_length]
        
        # Method 2: Show short names if no obvious prefix
        if len(task_names) <= 3:
            short_names = [name[:8] for name in task_names]
            description = ', '.join(short_names)
        else:
            short_names = [name[:8] for name in task_names[:2]]
            description = f"{', '.join(short_names)} +{len(task_names)-2}"
        
        return description[:max_length]
    
    def _find_common_prefix(self, strings: List[str]) -> str:
        """Find common prefix of string list"""
        if not strings:
            return ""
        
        # Find minimum string length
        min_length = min(len(s) for s in strings)
        
        # Find common prefix
        prefix = ""
        for i in range(min_length):
            char = strings[0][i]
            if all(s[i] == char for s in strings):
                prefix += char
            else:
                break
        
        # Strip trailing separators
        return prefix.rstrip('_-. ')

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

class TaskVectorProcessor:
    """Construct and transform target-task trajectory representations.

    Paper reference: main-paper ``sec:discovery`` and Algorithm
    ``alg:core_exp`` Phase 1.
    """
    
    @staticmethod
    def aggregate_representations(gradient_data: np.ndarray, 
                                 task_labels: np.ndarray,
                                 aggregation_method: str = 'mean',
                                 sample_weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str]]:
        """Average sample features to obtain each target-task trajectory.

        Checkpoint weighting is applied upstream by ``GradientDataLoader``;
        the default mean here implements the expectation over target examples
        in the task-trajectory equation of ``sec:discovery``.
        """
        unique_tasks = np.unique(task_labels)
        logger.info(f"status{len(unique_tasks)} task gradient sample ")
        logger.info(f" data : {gradient_data.shape}")
        
        task_vectors = []
        task_names = []
        
        for task in unique_tasks:
            
            task_mask = task_labels == task
            task_gradients = gradient_data[task_mask]
            
            if len(task_gradients) == 0:
                logger.warning(f" task {task} sample ,")
                continue
            
            # ``sec:discovery``: E_{z' sampled from task t}[tilde(Psi)(z')].
            if aggregation_method == 'mean':
                task_vector = np.mean(task_gradients, axis=0)
            elif aggregation_method == 'median':
                task_vector = np.median(task_gradients, axis=0)
            elif aggregation_method == 'max':
                task_vector = task_gradients[np.argmax(np.abs(task_gradients), axis=0), 
                                           np.arange(task_gradients.shape[1])]
            elif aggregation_method == 'weighted_mean' and sample_weights is not None:
                task_weights = sample_weights[task_mask]
                task_vector = np.average(task_gradients, axis=0, weights=task_weights)
            else:
                task_vector = np.mean(task_gradients, axis=0)
            
            task_vectors.append(task_vector)
            task_names.append(task)
            
            logger.debug(f" task {task}: sample {len(task_gradients)}status{np.linalg.norm(task_vector):.4f}")
        
        task_vectors = np.array(task_vectors)
        logger.info(f" completed task represent ,: {task_vectors.shape}")
        
        return task_vectors, task_names
    
    @staticmethod
    def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
        """Implementation helper."""
        return normalize(vectors, norm='l2', axis=1)
    
    @staticmethod
    def process_task_vectors(task_vectors: np.ndarray,
                           processing_strategy: str = 'direct',
                           pca_components: Union[int, float] = 0.95,
                           preserve_direction: bool = True) -> Tuple[np.ndarray, Dict]:
        """Implementation helper."""
        logger.info(f" using '{processing_strategy}' processing task ")
        logger.info(f" input : {task_vectors.shape}")
        
        processing_info = {
            'strategy': processing_strategy,
            'original_shape': task_vectors.shape,
            'steps': []
        }
        
        
        if processing_strategy == 'direct':
            processed_vectors, info = TaskVectorProcessor._direct_processing(task_vectors)
        elif processing_strategy == 'conservative_pca':
            processed_vectors, info = TaskVectorProcessor._conservative_pca_processing(
                task_vectors, pca_components
            )
        elif processing_strategy == 'pca':
            processed_vectors, info = TaskVectorProcessor._pca_processing(
                task_vectors, pca_components, preserve_direction
            )
        elif processing_strategy == 'random_projection':
            processed_vectors, info = TaskVectorProcessor._random_projection_processing(
                task_vectors, pca_components
            )
        else:
            raise ValueError(f" is not supported processing : {processing_strategy}")
        
        processing_info.update(info)
        
        processing_info['processed_shape'] = processed_vectors.shape
        
        logger.info(f" task processing completed : {task_vectors.shape} → {processed_vectors.shape}")
        
        return processed_vectors, processing_info
    
    @staticmethod
    def _direct_processing(task_vectors: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Implementation helper."""
        logger.info("📍 processing :")
        
        info = {
            'steps': ['direct_processing'],
            'dimensionality_reduction': False,
            'standardization': False
        }
        
        return task_vectors.copy(), info
    
    @staticmethod
    def _conservative_pca_processing(task_vectors: np.ndarray, 
                                   pca_components: Union[int, float]) -> Tuple[np.ndarray, Dict]:
        """Implementation helper."""
        logger.info("📍 PCA processing ( relationship )")
        
        n_tasks, n_features = task_vectors.shape
        
        
        if isinstance(pca_components, float) and 0 < pca_components < 1:
            
            target_components = pca_components
            logger.info(f"PCA: retain {target_components:.1%}status")
        else:
            
            target_components = min(int(pca_components), n_features, n_tasks - 1)
            logger.info(f"PCA:{n_features} → {target_components}status")
        
        
        pca = PCA(n_components=target_components, random_state=42)
        processed_vectors = pca.fit_transform(task_vectors)
        
        info = {
            'steps': ['conservative_pca'],
            'standardization': False,
            'pca_components': processed_vectors.shape[1],
            'explained_variance_ratio': np.sum(pca.explained_variance_ratio_),
            'pca_object': pca  
        }
        
        
        component_importance = pca.explained_variance_ratio_
        top5_importance = np.sum(component_importance[:5])
        
        if top5_importance > 0.8:
            logger.warning(f"⚠️ 5{top5_importance:.1%}status")
            info['potential_domination'] = True
        else:
            info['potential_domination'] = False
        
        logger.info(f"PCA completed :{task_vectors.shape[1]} → {processed_vectors.shape[1]}status"
                   f" retain {info['explained_variance_ratio']:.1%}")
        
        return processed_vectors, info
    
    @staticmethod
    def _pca_processing(task_vectors: np.ndarray, 
                       pca_components: Union[int, float],
                       preserve_direction: bool) -> Tuple[np.ndarray, Dict]:
        """Implementation helper."""
        logger.info("📍 PCA processing ( relationship )")
        
        processed_data = task_vectors.copy()
        info = {'steps': [], 'objects': {}}
        
        
        if not preserve_direction:
            logger.info("( relationship )...")
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            processed_data = scaler.fit_transform(processed_data)
            info['objects']['scaler'] = scaler
            info['steps'].append('standardization')
            info['standardization'] = True
        else:
            logger.info("( relationship )")
            info['standardization'] = False
        
        
        n_tasks, n_features = processed_data.shape
        
        if isinstance(pca_components, float) and 0 < pca_components < 1:
            target_components = pca_components
        else:
            target_components = min(int(pca_components), n_features, n_tasks - 1)
        
        pca = PCA(n_components=target_components, random_state=42)
        processed_data = pca.fit_transform(processed_data)
        
        info['objects']['pca'] = pca
        info['steps'].append('pca')
        info['pca_components'] = processed_data.shape[1]
        info['explained_variance_ratio'] = np.sum(pca.explained_variance_ratio_)
        
        logger.info(f"PCA completed : ratio {info['explained_variance_ratio']:.1%}")
        
        return processed_data, info
    
    @staticmethod
    def _random_projection_processing(task_vectors: np.ndarray,
                                    target_components: Union[int, float]) -> Tuple[np.ndarray, Dict]:
        """Implementation helper."""
        logger.info("📍 random processing ")
        
        from sklearn.random_projection import GaussianRandomProjection
        
        n_tasks, n_features = task_vectors.shape
        target_dim = min(int(target_components) if target_components > 1 else 100, 
                         n_features, n_tasks - 1)
        
        transformer = GaussianRandomProjection(n_components=target_dim, random_state=42)
        processed_data = transformer.fit_transform(task_vectors)
        
        info = {
            'steps': ['random_projection'],
            'target_dimensions': target_dim,
            'standardization': False,
            'objects': {'random_projection': transformer}
        }
        
        logger.info(f" random completed :{task_vectors.shape[1]} → {target_dim}status")
        
        return processed_data, info
    
class TaskRepresentationAnalyzer:
    """Analyze and cluster the task trajectories used for capability discovery.

    Paper reference: main-paper ``sec:discovery``.  The submitted MONA
    configuration selects the Leiden branch; the other branches are ablations.
    """
    
    @staticmethod
    def analyze_task_similarities(task_vectors: np.ndarray, task_names: List[str]) -> Dict:
        """Implementation helper."""
        from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
        
        logger.info(" analyzing task ...")
        
        
        cosine_sim = cosine_similarity(task_vectors)
        
        
        euclidean_dist = euclidean_distances(task_vectors)
        
        
        n_tasks = len(task_names)
        similarities = []
        
        for i in range(n_tasks):
            for j in range(i+1, n_tasks):
                similarities.append({
                    'task1': task_names[i],
                    'task2': task_names[j],
                    'cosine_similarity': cosine_sim[i, j],
                    'euclidean_distance': euclidean_dist[i, j]
                })
        
        
        similarities.sort(key=lambda x: x['cosine_similarity'], reverse=True)
        
        result = {
            'cosine_similarity_matrix': cosine_sim,
            'euclidean_distance_matrix': euclidean_dist,
            'task_names': task_names,
            'most_similar_pairs': similarities[:5],
            'least_similar_pairs': similarities[-5:],
            'average_similarity': np.mean([s['cosine_similarity'] for s in similarities])
        }
        
        logger.info(f" task : {result['average_similarity']:.4f}")
        if similarities:
            logger.info(f" task : {similarities[0]['task1']} - {similarities[0]['task2']}status{similarities[0]['cosine_similarity']:.4f})")
            logger.info(f" task : {similarities[-1]['task1']} - {similarities[-1]['task2']}status{similarities[-1]['cosine_similarity']:.4f})")
        
        return result
    
    @staticmethod
    def cluster_task_representations(task_vectors: np.ndarray, 
                                   task_names: List[str],
                                   method: str = 'spherical_kmeans',
                                   n_clusters: int = None,
                                   **kwargs) -> Dict:
        """Partition target tasks into intrinsic capabilities.

        Paper reference: ``sec:discovery`` and Algorithm ``alg:core_exp``
        Phase 1.  For the reported path, ``method='leiden'`` delegates to
        ``GraphClusterer`` without predefining the number of capabilities.
        """
        logger.info(f" using {method}status{len(task_names)} task clustering ")
        
        
        cluster_labels = TaskRepresentationAnalyzer._perform_clustering(
            task_vectors, method, n_clusters, **kwargs
        )
        
        
        clusters, cluster_stats = TaskRepresentationAnalyzer._organize_cluster_results(
            task_vectors, task_names, cluster_labels
        )
        
        result = {
            'method': method,
            'n_clusters_found': len(np.unique(cluster_labels[cluster_labels >= 0])),
            'cluster_labels': cluster_labels,
            'clusters': clusters,
            'cluster_stats': cluster_stats,
            'task_names': task_names
        }
                
        
        TaskRepresentationAnalyzer._print_cluster_info(cluster_stats)
        
        return result
    
    @staticmethod
    def _perform_clustering(
        vectors: np.ndarray,
        method: Literal["kmeans", "spherical_kmeans", "agglomerative", "dbscan", "hdbscan", "louvain", "leiden", "spectral"] = "spherical_kmeans",
        n_clusters: Optional[int] = None,
        eps: Optional[float] = None,
        min_samples: Optional[int] = None,
        min_cluster_size: Optional[int] = None,
        linkage: Literal["ward", "average", "complete", "single"] = "average",
        use_cosine: bool = True,
        random_state: int = 42,
        
        similarity_threshold: float = 0.1,
        resolution: float = 1.0,
        
        spectral_affinity: str = 'rbf',
        spectral_gamma: float = 1.0,
        spectral_n_neighbors: int = 10,
    ) -> np.ndarray:
        """Implementation helper."""
        n_samples, n_features = vectors.shape

        if method == "kmeans":
            if not n_clusters:
                
                n_clusters = min(max(2, int(np.sqrt(n_samples / 2))), 15)
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
            labels = kmeans.fit_predict(vectors)

        elif method == "spherical_kmeans":
            if not n_clusters:
                n_clusters = min(max(2, int(np.sqrt(n_samples / 2))), 15)
            
            clusterer = SphericalKMeans(n_clusters=n_clusters, random_state=random_state)
            labels = clusterer.fit_predict(vectors)

        elif method == "agglomerative":
            if not n_clusters:
                
                n_clusters = min(max(2, int(np.sqrt(n_samples / 2))), 15)
            if use_cosine:
                
                # dist_matrix = cosine_distances(vectors)
                clusterer = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    metric='cosine',
                    linkage=linkage
                )
                labels = clusterer.fit_predict(vectors)
            else:
                clusterer = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    metric='euclidean',
                    linkage=linkage
                )
                labels = clusterer.fit_predict(vectors)

        elif method == "dbscan":
            
            if eps is None:
                
                if use_cosine:
                    eps = 0.3  
                else:
                    from sklearn.neighbors import NearestNeighbors
                    neighbors = NearestNeighbors(n_neighbors=4)
                    neighbors_fit = neighbors.fit(vectors)
                    distances, _ = neighbors_fit.kneighbors(vectors)
                    eps = np.mean(distances[:, 3])  
            
            if min_samples is None:
                min_samples = max(2, int(np.log(n_samples)))  

            clusterer = DBSCAN(
                eps=eps,
                min_samples=min_samples,
                metric="cosine" if use_cosine else "euclidean"
            )
            labels = clusterer.fit_predict(vectors)

        elif method == "hdbscan":
            
            if min_cluster_size is None:
                min_cluster_size = max(3, int(n_samples * 0.05))  
            
            if min_samples is None:
                min_samples = min_cluster_size  

            distance_matrix = cosine_distances(vectors).astype(np.float64)
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="precomputed" if use_cosine else "euclidean"
            )
            labels = clusterer.fit_predict(distance_matrix) if use_cosine else clusterer.fit_predict(vectors)

        elif method == "louvain":
            if not LOUVAIN_AVAILABLE:
                logger.warning("Louvain,spherical_kmeans")
                return TaskRepresentationAnalyzer._perform_clustering(
                    vectors, "spherical_kmeans", n_clusters=n_clusters, 
                    random_state=random_state
                )
            
            logger.info(f"Louvain clustering : ={similarity_threshold}status{resolution}")
            
            clusterer = GraphClusterer(
                similarity_threshold=similarity_threshold,
                method='louvain',
                resolution=resolution,
                random_state=random_state
            )
            labels = clusterer.fit_predict(vectors)
            
        elif method == "leiden":
            if not LEIDEN_AVAILABLE:
                logger.warning("Leiden,Louvain")
                return TaskRepresentationAnalyzer._perform_clustering(
                    vectors, "louvain", similarity_threshold=similarity_threshold,
                    resolution=resolution, random_state=random_state
                )
            
            logger.info(f"Leiden clustering : ={similarity_threshold}status{resolution}")
            
            clusterer = GraphClusterer(
                similarity_threshold=similarity_threshold,
                method='leiden',
                resolution=resolution,
                random_state=random_state
            )
            labels = clusterer.fit_predict(vectors)

        elif method == "spectral":
            
            if not n_clusters:
                n_clusters = min(max(2, int(np.sqrt(n_samples / 2))), 15)
            
            
            if use_cosine:
                affinity = 'cosine'
                
                spectral_kwargs = {
                    'n_clusters': n_clusters,
                    'affinity': affinity,
                    'n_neighbors': min(spectral_n_neighbors, n_samples - 1),
                    'eigen_solver': 'arpack',
                    'assign_labels': 'kmeans',
                    'random_state': random_state,
                    'n_init': 10
                }
            else:
                affinity = spectral_affinity  # 'rbf', 'nearest_neighbors', 'polynomial'
                
                spectral_kwargs = {
                    'n_clusters': n_clusters,
                    'affinity': affinity,
                    'gamma': spectral_gamma,
                    'n_neighbors': min(spectral_n_neighbors, n_samples - 1),
                    'eigen_solver': 'arpack',
                    'assign_labels': 'kmeans',
                    'random_state': random_state,
                    'n_init': 10
                }
            
            logger.info(f" clustering parameter : n_clusters={n_clusters}, affinity={affinity}, "
                    f"n_neighbors={spectral_kwargs['n_neighbors']}")
            
            
            clusterer = SpectralClustering(**spectral_kwargs)
            labels = clusterer.fit_predict(vectors)

        else:
            raise ValueError(f" unknown clustering : {method}")

        return labels
    
    @staticmethod
    def _organize_cluster_results(task_vectors: np.ndarray, task_names: List[str], 
                                 cluster_labels: np.ndarray) -> Tuple[Dict, Dict]:
        """Implementation helper."""
        clusters = {}
        for i, (task_name, cluster_id) in enumerate(zip(task_names, cluster_labels)):
            if cluster_id not in clusters:
                clusters[cluster_id] = []
            clusters[cluster_id].append({
                'task_name': task_name,
                'vector': task_vectors[i],
                'index': i
            })
        
        
        cluster_stats = {}
        for cluster_id, tasks in clusters.items():
            if cluster_id == -1:  
                cluster_stats[cluster_id] = {
                    'size': len(tasks),
                    'task_names': [t['task_name'] for t in tasks],
                    'centroid': None,
                    'avg_distance_to_centroid': None
                }
            else:
                vectors = np.array([t['vector'] for t in tasks])
                centroid = np.mean(vectors, axis=0)
                distances = [np.linalg.norm(v - centroid) for v in vectors]
                
                cluster_stats[cluster_id] = {
                    'size': len(tasks),
                    'task_names': [t['task_name'] for t in tasks],
                    'centroid': centroid,
                    'avg_distance_to_centroid': np.mean(distances)
                }
        
        return clusters, cluster_stats
    
    @staticmethod
    def _print_cluster_info(cluster_stats: Dict) -> None:
        """Implementation helper."""
        for cluster_id, stats in cluster_stats.items():
            if cluster_id == -1:
                logger.info(f"status{stats['size']} task ): {', '.join(stats['task_names'])}")
            else:
                logger.info(f"status{cluster_id} ({stats['size']} task ): {', '.join(stats['task_names'])}")


#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
def save_clustering_results_to_json(clustering_results: Dict, task_names_list: List[str], output_path: str) -> None:
    """Implementation helper."""
    logger.info(" saving clustering result JSON...")
    
    
    cluster_dict = {}
    cluster_labels = clustering_results['cluster_labels']
    
    
    unique_labels = np.unique(cluster_labels)
    
    for cluster_id in unique_labels:
        
        cluster_mask = cluster_labels == cluster_id
        cluster_tasks = [task_names_list[i] for i in range(len(task_names_list)) if cluster_mask[i]]
        
        
        if cluster_id == -1:
            cluster_key = "noise"
        else:
            cluster_key = f"cluster{cluster_id}"
        
        cluster_dict[cluster_key] = cluster_tasks
    
    
    json_file_path = os.path.join(output_path, 'clustering_results.json')
    
    with open(json_file_path, 'w', encoding='utf-8') as f:
        json.dump(cluster_dict, f, ensure_ascii=False, indent=2)
    
    logger.info(f" clustering result saving : {json_file_path}")
    
    
    logger.info(" clustering result :")
    for cluster_key, tasks in cluster_dict.items():
        logger.info(f"  {cluster_key}: {len(tasks)} task ")
        if len(tasks) <= 5:  
            logger.info(f" task : {', '.join(tasks)}")
        else:  
            logger.info(f" task : {', '.join(tasks[:3])} ... ({len(tasks)}status")

def save_comprehensive_results(clustering_results: Dict, 
                             similarity_results: Dict,
                             quality_results: Dict,
                             stability_results: Dict,
                             task_names_list: List[str],
                             output_path: str) -> None:
    """Implementation helper."""
    logger.info(" saving analyzing result ...")
        
    
    save_clustering_results_to_json(clustering_results, task_names_list, output_path)
    
    
    detailed_results = {
        " clustering ": clustering_results['method'],
        " discover count ": clustering_results['n_clusters_found'],
        " clustering ": {},
        "Implementation detail.": {},
        " task ": {
            "Implementation detail.": similarity_results['average_similarity'],
            " task ": [
                {
                    " task 1": pair['task1'],
                    " task 2": pair['task2'], 
                    "Implementation detail.": round(pair['cosine_similarity'], 4)
                } for pair in similarity_results['most_similar_pairs']
            ],
            " task ": [
                {
                    " task 1": pair['task1'],
                    " task 2": pair['task2'],
                    "Implementation detail.": round(pair['cosine_similarity'], 4)
                } for pair in similarity_results['least_similar_pairs']
            ]
        },
        "Implementation detail.": {
            "Implementation detail.": quality_results.get('silhouette_score'),
            "Calinski-Harabasz": quality_results.get('calinski_harabasz_score'),
            "Davies-Bouldin": quality_results.get('davies_bouldin_score'),
            "Implementation detail.": quality_results.get('noise_ratio'),
            " distribution ": quality_results.get('cluster_sizes'),
            "Implementation detail.": quality_results.get('size_balance_ratio')
        }
    }
    
    
    if 'error' not in stability_results:
        detailed_results["Implementation detail."] = {
            "ARI": stability_results.get('mean_ari'),
            "ARI": stability_results.get('std_ari'),
            "Implementation detail.": stability_results.get('cluster_count_mean'),
            "Implementation detail.": stability_results.get('cluster_count_std'),
            " succeeded ": stability_results.get('n_runs_successful')
        }
    
    
    cluster_labels = clustering_results['cluster_labels']
    unique_labels = np.unique(cluster_labels)
    
    for cluster_id in unique_labels:
        cluster_mask = cluster_labels == cluster_id
        cluster_tasks = [task_names_list[i] for i in range(len(task_names_list)) if cluster_mask[i]]
        
        if cluster_id == -1:
            cluster_key = "Implementation detail."
        else:
            cluster_key = f"status{cluster_id}"
        
        
        detailed_results[" clustering "][cluster_key] = cluster_tasks
        
        
        if cluster_id in clustering_results['cluster_stats']:
            stats = clustering_results['cluster_stats'][cluster_id]
            detailed_results["Implementation detail."][cluster_key] = {
                " task count ": stats['size'],
                "Implementation detail.": stats.get('avg_distance_to_centroid')
            }
    
    
    detailed_json_path = os.path.join(output_path, 'detailed_clustering_analysis.json')
    with open(detailed_json_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=2, default=str)
    
    logger.info(f" analyzing result saving : {detailed_json_path}")


def main():
    """Implementation helper."""
    args = parse_args()
    set_random_seed(args.seed)
    
    
    os.makedirs(args.output_path, exist_ok=True)
    
    
    logger.info(" task grouping ...")
    task_names, task_groups = prepare_task_groups(
        args.target_task_names, 
        args.group_tasks, 
        args.task_groups_file
    )
    
    
    logger.info(" loading gradient data ...")
    gradient_loader = GradientDataLoader(
        validation_path_template=args.validation_gradient_path,
        base_dir=args.original_gradient_dir,
        normalize=False
    )
    
    
    gradients_dict = gradient_loader.collect_gradients(
        task_names=task_names,
        ckpts=args.ckpts,
        checkpoint_weights=args.checkpoint_weights,
        analyze_ckpts=args.analyze_ckpts,
        task_groups=task_groups,
        load_selfins=False  
    )
    
    if not gradients_dict:
        logger.error("No gradients could be loaded. Exiting.")
        sys.exit(1)
    
    
    gradient_loader.summary_statistics(gradients_dict)
    
    
    logger.info(" processing gradient data ...")
    gradient_processor = GradientDataProcessor(
        sample_ratio=args.sample_ratio,
        fixed_samples=args.fixed_samples,
        balance_strategy=args.balance_strategy,
        standardize=args.standardize
    )
    
    processed_data = gradient_processor.process_gradients(
        gradients_dict=gradients_dict,
        return_indices=True
    )
    
    if not processed_data:
        logger.error("No valid data after preprocessing")
        sys.exit(1)
    
    
    gradient_data, task_labels, sample_indices = gradient_processor.get_analysis_data(processed_data)
    
    if gradient_data is None:
        logger.error("No valid gradient data available for analysis")
        sys.exit(1)
    
    logger.info(f" analyzing data : {gradient_data.shape}")
    logger.info(f" task count : {len(task_labels)}")
    logger.info(f" task : {np.unique(task_labels)}")
    
    
    logger.info(" computing task represent ...")
    task_vectors, task_names_list = TaskVectorProcessor.aggregate_representations(
        gradient_data, 
        task_labels,
        aggregation_method='mean'
    )

    
    logger.info(" processing task ...")
    normalized_task_vectors = TaskVectorProcessor.normalize_vectors(task_vectors)
    task_vectors, processing_info = TaskVectorProcessor.process_task_vectors(
        normalized_task_vectors,
        processing_strategy=getattr(args, 'processing_strategy', 'direct'),
        pca_components=args.pca_components,
        preserve_direction=True
    )

    
    logger.info(" analyzing task ...")
    similarity_results = TaskRepresentationAnalyzer.analyze_task_similarities(task_vectors, task_names_list)
    
    
    similarity_output_path = os.path.join(args.output_path, 'task_similarity_matrix.npy')
    np.save(similarity_output_path, similarity_results['cosine_similarity_matrix'])
    logger.info(f" task saving : {similarity_output_path}")
    
    
    logger.info(" task represent clustering ...")
    clustering_results = TaskRepresentationAnalyzer.cluster_task_representations(
        task_vectors, 
        task_names_list,
        random_state=args.seed,
        method=args.clustering_method,
        use_cosine=args.clustering_metric == 'cosine',
        n_clusters=args.n_clusters if args.n_clusters > 0 else None,
        eps=args.dbscan_eps,
        min_samples=args.dbscan_min_samples or args.hdbscan_min_samples,
        min_cluster_size=args.hdbscan_min_cluster_size,
        similarity_threshold=args.similarity_threshold,
        resolution=args.resolution,
        
        spectral_affinity=getattr(args, 'spectral_affinity', 'rbf'),
        spectral_gamma=getattr(args, 'spectral_gamma', 1.0),
        spectral_n_neighbors=getattr(args, 'spectral_n_neighbors', 10),
    )
    
    
    logger.info(" clustering ...")
    quality_evaluator = ClusterQualityEvaluator()
    quality_results = quality_evaluator.evaluate_clustering(
        task_vectors,
        clustering_results['cluster_labels'],
        original_data=gradient_data
    )
    
    
    quality_report = quality_evaluator.generate_quality_report(
        quality_results, args.output_path
    )
    print(quality_report)

    
    logger.info(" clustering ...")
    
    
    stability_evaluator = ClusterStabilityEvaluator(random_state=args.seed)
    
    
    stability_kwargs = prepare_stability_params(args)
    
    
    stability_results = stability_evaluator.evaluate_stability(
        data=task_vectors,
        clustering_method=args.clustering_method,
        n_runs=10,  
        **stability_kwargs
    )
    
    
    stability_report = stability_evaluator.generate_stability_report(
        stability_results, args.output_path
    )
    print(stability_report)

    
    logger.info(" saving clustering result ...")
    save_comprehensive_results(
        clustering_results=clustering_results,
        similarity_results=similarity_results,
        quality_results=quality_results,
        stability_results=stability_results,
        task_names_list=task_names_list,
        output_path=args.output_path
    )

    
    if args.task_groups_file and os.path.exists(args.task_groups_file):
        logger.info(" task grouping ...")
        
        
        predicted_clustering = {}
        cluster_labels = clustering_results['cluster_labels']
        unique_labels = np.unique(cluster_labels)
        
        for cluster_id in unique_labels:
            cluster_mask = cluster_labels == cluster_id
            cluster_tasks = [task_names_list[i] for i in range(len(task_names_list)) if cluster_mask[i]]
            
            if cluster_id == -1:
                cluster_key = "noise"
            else:
                cluster_key = f"cluster{cluster_id}"
            
            predicted_clustering[cluster_key] = cluster_tasks
        
        
        overlap_results = compare_clustering_with_ground_truth(
            predicted_clustering=predicted_clustering,
            ground_truth_file=args.task_groups_file,
            output_path=args.output_path
        )
        
    else:
        logger.info(" task grouping file ,")
    
    
    logger.info(" generating visualization ...")    
    visualizer = TaskClusterVisualizer(figsize=(15, 10), dpi=300)  

    
    visualizer.visualize_task_representations(
        task_vectors, 
        task_names_list, 
        clustering_results['cluster_labels'], 
        args.output_path, 
        args.reduction_method,
        show_task_names=False,  
        max_tasks_to_label=20
    )
    
    
    visualizer.visualize_similarity_matrix(
        similarity_results['cosine_similarity_matrix'], 
        task_names_list, 
        args.output_path,
        max_labels=25  
    )
    
    
    visualizer.visualize_cluster_statistics(
        clustering_results['cluster_stats'], 
        args.output_path
    )



if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(" execute error :")
        sys.exit(1)

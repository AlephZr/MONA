"""Capability attribution, budget allocation, and curriculum materialization.

Paper references:
    - Main paper: "Capability Attribution" (``sec:cap_attr``).
    - Main paper: "Data Curation for Curriculum Learning"
      (``sec:curation``), including budget allocation (``sec:budget``).
    - Technical appendix: Algorithm ``alg:core_exp``, Phases 2 and 3.

The submitted path uses ``dominant`` filtering for the non-exclusive
``delta``-tolerance assignment, ``pool_selfins`` for capability-wise budget
allocation, descending trajectory influence for hard pool sampling, and
``group_config`` plus ``mix_ratio`` to materialize the inferred curriculum and
replay.  Other strategies in this module implement reported ablations or
diagnostic alternatives.
"""
import argparse
import os
import json
import logging
from collections import Counter
from itertools import combinations
import random
from typing import Dict, List, Optional, Union, Any
import numpy as np
import pandas as pd
from datasets import load_from_disk, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.nn.functional import softmax


from utils import (
    set_random_seed
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


from abc import ABC, abstractmethod


class SamplingStrategy(ABC):
    """Implementation helper."""
    
    def __init__(self, core):
        self.core = core
    
    @abstractmethod
    def sample(self) -> list[int]:
        """Implementation helper."""
        pass


class ProgressiveSamplingStrategy(SamplingStrategy):
    """Implementation helper."""
    
    def sample(self) -> list[int]:
        
        for task in self.core.target_task_names:
            self.core.task_indices[task] = []
            
        task_selected_counts = {task: 0 for task in self.core.target_task_names}
        current_task_selfins = self.core.init_task_selfins.copy()
        
        all_indices = set()
        max_iterations = 100
        
        iteration = 0
        while len(all_indices) < self.core.max_samples and iteration < max_iterations:
            iteration += 1
            
            remaining_samples = self.core.max_samples - len(all_indices)
            
            total_selfins = sum(current_task_selfins.values())
            
            
            for task_name in self.core.target_task_names:
                
                new_samples = int(remaining_samples * current_task_selfins[task_name] / total_selfins)
                new_samples = max(1, new_samples)  
                
                
                new_logic_indices = self.core._select_task_samples(
                    task_name, new_samples, self.core.task_indices, task_selected_counts)
                
                
                self.core.task_indices[task_name].extend(new_logic_indices)
                
                
                new_physical_indices = [idx for idx in new_logic_indices if idx not in all_indices]
                all_indices.update(new_physical_indices)
            
            
            for task_name in self.core.target_task_names:
                current_task_selfins[task_name] = self.core.calculate_subset_selfins(
                    self.core.task_indices[task_name], self.core.score, method='mean')
            
            
            if iteration % 5 == 0 or len(all_indices) >= self.core.max_samples:
                self.core._print_distribution_info(
                    self.core.task_indices, current_task_selfins, iteration)
        
        
        self.core._print_distribution_info(
            self.core.task_indices, current_task_selfins, iteration, final=True)
        
        return list(all_indices)


class GapProportionalSamplingStrategy(SamplingStrategy):
    """Implementation helper."""
    
    def sample(self) -> list[int]:
        
        for task in self.core.target_task_names:
            self.core.task_indices[task] = []
            
        task_selected_counts = {task: 0 for task in self.core.target_task_names}
        current_task_selfins = self.core.init_task_selfins.copy()
        
        all_indices = set()
        max_iterations = 100
        
        iteration = 0
        while len(all_indices) < self.core.max_samples and iteration < max_iterations:
            iteration += 1
            
            remaining_samples = self.core.max_samples - len(all_indices)
            
            
            total_selfins = sum(current_task_selfins.values())
            target_distribution = {task: selfins/total_selfins for task, selfins in current_task_selfins.items()}
            
            
            total_indices = sum(len(indices) for indices in self.core.task_indices.values())
            current_distribution = {
                task: len(indices)/total_indices if total_indices > 0 else 0 
                for task, indices in self.core.task_indices.items()
            }
            
            
            distribution_gap = {
                task: target_distribution[task] - current_distribution[task]
                for task in self.core.target_task_names
            }
            
            
            sorted_tasks = sorted(self.core.target_task_names, key=lambda t: distribution_gap[t], reverse=True)
            
            
            positive_gaps = {task: gap for task, gap in distribution_gap.items() if gap > 0}
            total_positive_gap = sum(positive_gaps.values())
            
            
            for task_name in sorted_tasks:
                
                if distribution_gap[task_name] <= 0:
                    continue
                    
                
                if total_positive_gap <= 1e-6:
                    
                    positive_tasks = len(positive_gaps)
                    if positive_tasks > 0:
                        new_samples = remaining_samples // positive_tasks
                    else:
                        new_samples = 0
                else:
                    gap_ratio = distribution_gap[task_name] / total_positive_gap
                    new_samples = int(remaining_samples * gap_ratio)
                    new_samples = max(1, new_samples)  
                
                
                new_logic_indices = self.core._select_task_samples(
                    task_name, new_samples, self.core.task_indices, task_selected_counts)
                
                
                self.core.task_indices[task_name].extend(new_logic_indices)
                
                
                new_physical_indices = [idx for idx in new_logic_indices if idx not in all_indices]
                all_indices.update(new_physical_indices)
            
            
            for task_name in self.core.target_task_names:
                current_task_selfins[task_name] = self.core.calculate_subset_selfins(
                    self.core.task_indices[task_name], self.core.score, method='mean')
            
            
            if iteration % 5 == 0 or len(all_indices) >= self.core.max_samples:
                self.core._print_distribution_info(
                    self.core.task_indices, current_task_selfins, iteration)
        
        
        self.core._print_distribution_info(
            self.core.task_indices, current_task_selfins, iteration, final=True)
        
        return list(all_indices)


class DistributionMatchingSamplingStrategy(SamplingStrategy):
    """Implementation helper."""
    
    def sample(self) -> list[int]:
        
        for task in self.core.target_task_names:
            self.core.task_indices[task] = []
            
        task_selected_counts = {task: 0 for task in self.core.target_task_names}
        current_task_selfins = self.core.init_task_selfins.copy()
        
        all_indices = set()
        max_iterations = 100
        
        iteration = 0
        while len(all_indices) < self.core.max_samples and iteration < max_iterations:
            iteration += 1
            
            remaining_samples = self.core.max_samples - len(all_indices)
            
            
            total_selfins = sum(current_task_selfins.values())
            target_distribution = {task: selfins/total_selfins for task, selfins in current_task_selfins.items()}
            
            
            total_current_samples = sum(len(indices) for indices in self.core.task_indices.values())
            total_target_samples = total_current_samples + remaining_samples

            
            target_count = {}
            for task_name in self.core.target_task_names:
                
                theoretical_count = target_distribution[task_name] * total_target_samples
                current_count = len(self.core.task_indices[task_name])
                
                needed_samples = max(0, theoretical_count - current_count)
                target_count[task_name] = needed_samples

            
            total_needed = sum(target_count.values())
            if total_needed > remaining_samples:
                scale_factor = remaining_samples / total_needed
                target_count = {task: count * scale_factor for task, count in target_count.items()}

            
            for task_name in self.core.target_task_names:
                
                if target_count[task_name] <= 0:
                    continue
                    
                new_samples = int(target_count[task_name])
                
                new_samples = max(1, new_samples)
                
                
                new_logic_indices = self.core._select_task_samples(
                    task_name, new_samples, self.core.task_indices, task_selected_counts)
                
                
                self.core.task_indices[task_name].extend(new_logic_indices)
                
                
                new_physical_indices = [idx for idx in new_logic_indices if idx not in all_indices]
                all_indices.update(new_physical_indices)
            
            
            for task_name in self.core.target_task_names:
                current_task_selfins[task_name] = calculate_subset_selfins(
                    self.core.task_indices[task_name], self.core.score, method='mean')
            
            
            if iteration % 5 == 0 or len(all_indices) >= self.core.max_samples:
                self.core._print_distribution_info(
                    self.core.task_indices, current_task_selfins, iteration)
        
        
        self.core._print_distribution_info(
            self.core.task_indices, current_task_selfins, iteration, final=True)
        
        return list(all_indices)


class OneshotSamplingStrategy(SamplingStrategy):
    """Implementation helper."""
    
    def sample(self) -> list[int]:
        
        current_task_selfins = self.core.init_task_selfins.copy()
        total_selfins = sum(current_task_selfins.values())
        
        
        all_indices = []
        
        
        for task in self.core.target_task_names:
            self.core.task_indices[task] = []
        
        
        for task_name in self.core.target_task_names:
            
            task_samples = int(self.core.max_samples * current_task_selfins[task_name] / total_selfins)
            
            if self.core.use_soft:
                
                indices = self.core.task_sorted_indices[task_name]
                if indices:
                    
                    selected_indices = self.core.softmax_weighted_sampling(indices, task_samples, task_name)
                    self.core.task_indices[task_name] = selected_indices
            else:
                
                self.core.task_indices[task_name] = self.core.task_sorted_indices[task_name][:task_samples]
            
            
            all_indices.extend(self.core.task_indices[task_name])
                
        unique_indices = set(all_indices)
        print(f" sampling completed , selection {len(all_indices)} sample ( sample {len(unique_indices)}status")
        
        
        self.core._print_distribution_info(
            self.core.task_indices, current_task_selfins, 1, final=True)
            
        return all_indices


class TargetSelfinsSamplingStrategy(SamplingStrategy):
    """Implementation helper."""
    
    def sample(self) -> list[int]:
        if not self.core.task_selfins_data:
            print(" warning : task self-influence data , distribution sampling ")
            return DistributionMatchingSamplingStrategy(self.core).sample()
            
        
        for task in self.core.target_task_names:
            self.core.task_indices[task] = []
            
        task_selected_counts = {task: 0 for task in self.core.target_task_names}
        
        
        target_task_selfins = {}
        for task_name in self.core.target_task_names:
            if task_name in self.core.task_selfins_data:
                
                target_task_selfins[task_name] = self.core.task_selfins_data[task_name]['weighted']
                
                target_task_selfins[task_name] *= self.core.task_weights.get(task_name, 1.0)
                print(f" task {task_name} self-influence : {target_task_selfins[task_name]}")
            else:
                
                target_task_selfins[task_name] = self.core.init_task_selfins[task_name]
                print(f" task {task_name} not found self-influence data , using self-influence : {target_task_selfins[task_name]}")
        
        
        all_indices = set()
        max_iterations = 100
        
        iteration = 0
        while len(all_indices) < self.core.max_samples and iteration < max_iterations:
            iteration += 1
            
            remaining_samples = self.core.max_samples - len(all_indices)
            
            
            total_selfins = sum(target_task_selfins.values())
            target_distribution = {task: selfins/total_selfins for task, selfins in target_task_selfins.items()}
            
            
            total_indices = sum(len(indices) for indices in self.core.task_indices.values())
            
            
            total_target_samples = total_indices + remaining_samples

            
            target_count = {}
            for task_name in self.core.target_task_names:
                
                theoretical_count = target_distribution[task_name] * total_target_samples
                current_count = len(self.core.task_indices[task_name])
                
                needed_samples = max(0, theoretical_count - current_count)
                target_count[task_name] = needed_samples

            
            total_needed = sum(target_count.values())
            if total_needed > remaining_samples:
                scale_factor = remaining_samples / total_needed
                target_count = {task: count * scale_factor for task, count in target_count.items()}

            
            for task_name in self.core.target_task_names:
                
                if target_count[task_name] <= 0:
                    continue
                    
                new_samples = int(target_count[task_name])
                
                new_samples = max(1, new_samples)
                
                
                new_logic_indices = self.core._select_task_samples(
                    task_name, new_samples, self.core.task_indices, task_selected_counts)
                
                
                self.core.task_indices[task_name].extend(new_logic_indices)
                
                
                new_physical_indices = [idx for idx in new_logic_indices if idx not in all_indices]
                all_indices.update(new_physical_indices)
            
            
            if iteration % 5 == 0 or len(all_indices) >= self.core.max_samples:
                self.core._print_distribution_info(
                    self.core.task_indices, target_task_selfins, iteration)
        
        
        self.core._print_distribution_info(
            self.core.task_indices, target_task_selfins, iteration, final=True)
        
        return list(all_indices)


class PoolSelfinsSamplingStrategy(SamplingStrategy):
    """Allocate the subset budget from capability-pool self-influence means.

    Paper reference: main-paper ``sec:budget`` and Algorithm
    ``alg:core_exp`` Phase 3.  The iterative allocation preserves the target
    ratio while accounting for examples shared by multiple capability pools.
    """
    
    def sample(self) -> list[int]:
        
        for task in self.core.target_task_names:
            self.core.task_indices[task] = []
            
        task_selected_counts = {task: 0 for task in self.core.target_task_names}
        
        # ``sec:budget``: Inf^Self(c_k) is the mean magnitude signal over the
        # training examples attributed to capability c_k.
        pool_selfins = {}
        for task_name in self.core.target_task_names:
            indices = self.core.task_sorted_indices[task_name]
            if indices:
                
                pool_avg_selfins = self.core.calculate_subset_selfins(indices, self.core.score)
                
                pool_selfins[task_name] = pool_avg_selfins * self.core.task_weights.get(task_name, 1.0)
                print(f" task {task_name} data self-influence : {pool_selfins[task_name]:.4f} ( sample : {len(indices)})")
            else:
                pool_selfins[task_name] = 0
                print(f" warning : task {task_name} data ")
                
        
        if sum(pool_selfins.values()) == 0:
            print(" warning : task self-influence 0, task count sample ")
            for task_name in self.core.target_task_names:
                pool_selfins[task_name] = 1.0 * self.core.task_weights.get(task_name, 1.0)
        
        
        all_indices = set()
        max_iterations = 100
        
        iteration = 0
        while len(all_indices) < self.core.max_samples and iteration < max_iterations:
            iteration += 1
            
            remaining_samples = self.core.max_samples - len(all_indices)
            
            # ``sec:budget``: N_k is proportional to Inf^Self(c_k).
            total_selfins = sum(pool_selfins.values())
            target_distribution = {task: selfins/total_selfins for task, selfins in pool_selfins.items()}
            
            
            total_indices = sum(len(indices) for indices in self.core.task_indices.values())
            
            
            total_target_samples = total_indices + remaining_samples

            
            target_count = {}
            for task_name in self.core.target_task_names:
                
                theoretical_count = target_distribution[task_name] * total_target_samples
                current_count = len(self.core.task_indices[task_name])
                
                needed_samples = max(0, theoretical_count - current_count)
                target_count[task_name] = needed_samples

            
            total_needed = sum(target_count.values())
            if total_needed > remaining_samples:
                scale_factor = remaining_samples / total_needed
                target_count = {task: count * scale_factor for task, count in target_count.items()}

            
            for task_name in self.core.target_task_names:
                
                if target_count[task_name] <= 0:
                    continue
                    
                new_samples = int(target_count[task_name])
                
                new_samples = max(1, new_samples)
                
                
                new_logic_indices = self.core._select_task_samples(
                    task_name, new_samples, self.core.task_indices, task_selected_counts)
                
                
                self.core.task_indices[task_name].extend(new_logic_indices)
                
                
                new_physical_indices = [idx for idx in new_logic_indices if idx not in all_indices]
                all_indices.update(new_physical_indices)
            
            
            if iteration % 5 == 0 or len(all_indices) >= self.core.max_samples:
                self.core._print_distribution_info(
                    self.core.task_indices, pool_selfins, iteration)
        
        
        self.core._print_distribution_info(
            self.core.task_indices, pool_selfins, iteration, final=True)
        
        return list(all_indices)


class GroupConfigParser:
    """Parse the capability order used to materialize the curriculum.

    Paper reference: the greedy ordering rule in ``sec:curation`` and
    Algorithm ``alg:core_exp`` Phase 3.  The inferred order is recorded in the
    experiment command and passed to this script as ``group_config``.
    """
    
    @staticmethod
    def parse_group_config(group_config_str: str) -> List[List[str]]:
        """Implementation helper."""
        if not group_config_str:
            return None
        
        try:
            groups = []
            for group_str in group_config_str.split(';'):
                group_str = group_str.strip()
                if group_str:
                    tasks = [task.strip() for task in group_str.split(',') if task.strip()]
                    if tasks:
                        groups.append(tasks)
            
            print(f" parse grouping : {groups}")
            return groups if groups else None
            
        except Exception as e:
            print(f" parse grouping failed : {e}")
            return None
    
    @staticmethod
    def validate_group_config(group_config: List[List[str]], 
                             available_tasks: List[str]) -> bool:
        """Implementation helper."""
        if not group_config:
            return True
        
        all_config_tasks = set()
        for group in group_config:
            for task in group:
                if task in all_config_tasks:
                    print(f" warning : task {task}status")
                all_config_tasks.add(task)
                
                if task not in available_tasks:
                    print(f" warning : task {task} task ")
                    return False
        
        return True
    

class DataSelector:
    """Select high-influence examples under capability-specific budgets.

    Paper reference: ``sec:budget`` and Algorithm ``alg:core_exp`` Phase 3.
    Logical membership may overlap across capabilities, whereas the physical
    output contains each selected example once.
    """
    
    def __init__(self, score: list, target_task_names: list[str], 
                 task_sorted_indices: dict[str, list[int]],
                 max_samples: int, use_soft: bool = False, 
                 soft_temp: float = 0.001,
                 task_tracinf_scores: dict[str, list] = None,
                 task_weights: dict[str, float] = None,
                 task_selfins_data: dict[str, dict] = None):
        """Implementation helper."""
        self.score = score
        self.target_task_names = target_task_names
        self.task_sorted_indices = task_sorted_indices
        self.max_samples = max_samples
        self.use_soft = use_soft
        self.soft_temp = soft_temp
        self.task_tracinf_scores = task_tracinf_scores
        
        
        self.task_weights = task_weights or {task: 1.0 for task in target_task_names}
        
        
        self.task_selfins_data = task_selfins_data
        
        
        self.init_task_selfins = self._calculate_initial_selfins()
        
        
        self.task_indices = {task: [] for task in self.target_task_names}
        
        
        self.strategies = {
            'progressive': ProgressiveSamplingStrategy(self),
            'gap_prop': GapProportionalSamplingStrategy(self),
            'distmatch': DistributionMatchingSamplingStrategy(self),
            'oneshot': OneshotSamplingStrategy(self),
            'target_selfins': TargetSelfinsSamplingStrategy(self),
            'pool_selfins': PoolSelfinsSamplingStrategy(self)
        }
    
    def calculate_subset_selfins(self, indices: list, selfins_list: list, method: str = 'mean'):
        """Implementation helper."""
        
        subset_scores = [selfins_list[i] for i in indices]
        
        
        if method == 'sum':
            return sum(subset_scores) if subset_scores else 0
            
        elif method == 'mean':
            return sum(subset_scores) / len(subset_scores) if subset_scores else 0
        
        elif method == 'max':
            return max(subset_scores) if subset_scores else 0
        
        elif method == 'min':
            return min(subset_scores) if subset_scores else 0
        
        elif method == 'median':
            if subset_scores:
                sorted_scores = sorted(subset_scores)
                return sorted_scores[len(sorted_scores)//2]
            else:
                return 0
            
        elif method == 'both':
            results = {}
            results["sum"] = sum(subset_scores) if subset_scores else 0
            results["mean"] = sum(subset_scores) / len(subset_scores) if subset_scores else 0
            results["max"] = max(subset_scores) if subset_scores else 0
            results["min"] = min(subset_scores) if subset_scores else 0
            
            if subset_scores:
                sorted_scores = sorted(subset_scores)
                results["median"] = sorted_scores[len(sorted_scores)//2]
                
            return results
        
        else:
            raise ValueError(f"Unknown method: {method}")

    def _calculate_initial_selfins(self) -> dict[str, float]:
        """Implementation helper."""
        init_subset_num = self.max_samples // len(self.target_task_names)
        task_selfins = {}
        for task in self.target_task_names:
            init_indices = self.task_sorted_indices[task][:init_subset_num]
            base_selfins = self.calculate_subset_selfins(
                init_indices, self.score, method='mean')
            
            task_selfins[task] = base_selfins * self.task_weights.get(task, 1.0)
        return task_selfins
    
    def softmax_weighted_sampling(self, indices: list[int], 
                                 num_samples: int,
                                 task_name: str = None) -> list[int]:
        """
        Paper reference: Appendix ``app:soft_sampling``.  This is the
        stochastic ablation; the submitted default uses descending hard
        sampling as specified in ``sec:budget``.
        
            
            
        
"""
        if not indices:
            return []
        
        
        if not task_name:
            raise ValueError("task_name parameter influence ")
            
        if not self.task_tracinf_scores:
            raise ValueError(" task influence (task_tracinf_scores), unable to sampling ")
            
        if task_name not in self.task_tracinf_scores:
            raise ValueError(f" task '{task_name}' influence does not exist ")
        
        
        task_scores = torch.tensor([self.task_tracinf_scores[task_name][idx] for idx in indices])
        
        
        instance_weight = softmax(task_scores / self.soft_temp, dim=0).cpu().numpy()
        
        
        if num_samples < len(indices):
            
            selected_indices = np.random.choice(
                indices, 
                size=num_samples,
                p=instance_weight, 
                replace=False
            )
        else:
            
            oversample_times = num_samples // len(indices)
            remaining_samples = num_samples % len(indices)
            
            selected_indices = []
            
            for _ in range(oversample_times):
                selected_indices.extend(indices)
            
            
            if remaining_samples > 0:
                selected_indices.extend(np.random.choice(
                    indices,
                    size=remaining_samples,
                    p=instance_weight,
                    replace=False
                ))
        
        return [int(idx) for idx in selected_indices]
    
    def random_sampling(self, indices: list[int], 
                    num_samples: int,
                    task_name: str = None) -> list[int]:
        """Implementation helper."""
        print(f" execute random sampling : task {task_name}status{num_samples} sample ")
        if not indices:
            return []
        
        
        selected_indices = []
        
        if num_samples < len(indices):
            
            selected_indices = np.random.choice(
                indices, 
                size=num_samples,
                replace=False  
            )
        else:
            
            oversample_times = num_samples // len(indices)
            remaining_samples = num_samples % len(indices)
            
            
            for _ in range(oversample_times):
                selected_indices.extend(indices)
            
            
            if remaining_samples > 0:
                additional_indices = np.random.choice(
                    indices,
                    size=remaining_samples,
                    replace=False  
                )
                selected_indices.extend(additional_indices)
        
        
        return [int(idx) for idx in selected_indices]

    def hard_sampling_with_oversampling(self, indices: list[int], num_samples: int, 
                                   selected_count: int) -> list[int]:
        """Implementation helper."""
        if not indices:
            return []
        
        start_idx = selected_count
        available_indices = indices
        
        
        remaining_available = len(available_indices) - start_idx
        if num_samples <= remaining_available:
            end_idx = start_idx + num_samples
            return available_indices[start_idx:end_idx]
        else:
            
            remaining_indices = available_indices[start_idx:]
            selected_indices = list(remaining_indices)
            
            
            still_needed = num_samples - len(remaining_indices)
            
            if still_needed > 0:
                
                repeat_times = still_needed // len(available_indices)
                remaining_samples = still_needed % len(available_indices)
                
                
                for _ in range(repeat_times):
                    selected_indices.extend(available_indices)
                
                
                if remaining_samples > 0:
                    selected_indices.extend(available_indices[:remaining_samples])
                
                print(f" sampling sampling : {num_samples} sample ,"
                    f"status{len(available_indices)} , selection {repeat_times} + {remaining_samples} sample ")
            
            return selected_indices
    
    def _select_task_samples(self, task_name: str, new_samples: int, 
                            task_indices: dict[str, list[int]], 
                            task_selected_counts: dict[str, int]) -> list[int]:
        """Implementation helper."""
        if self.use_soft:
            
            
            all_task_indices = set(self.task_sorted_indices[task_name])
            selected_task_indices = set(task_indices[task_name])
            available_indices = list(all_task_indices - selected_task_indices)
            
            if not available_indices:
                print(f" task {task_name} index using , unable to selection sample ")
                return []
            
            
            return self.softmax_weighted_sampling(available_indices, new_samples, task_name)
            # return self.random_sampling(available_indices, new_samples, task_name)
        else:
            
            available_indices = self.task_sorted_indices[task_name]
            
            if not available_indices:
                print(f" task {task_name} sample ")
                return []
            
            
            new_indices = self.hard_sampling_with_oversampling(
                available_indices, new_samples, task_selected_counts[task_name])
            
            
            if new_indices:
                
                actual_new_count = min(new_samples, len(available_indices) - task_selected_counts[task_name])
                if actual_new_count > 0:
                    task_selected_counts[task_name] += actual_new_count
                else:
                    
                    task_selected_counts[task_name] = len(available_indices)
                    
            return new_indices
            
    def _print_distribution_info(self, task_indices: dict[str, list[int]], 
                                task_selfins: dict[str, float], 
                                iteration: int, final: bool = False):
        """Implementation helper."""
        total_indices = sum(len(indices) for indices in task_indices.values())
        if total_indices == 0:
            return
            
        current_distribution = {
            task: len(indices)/total_indices 
            for task, indices in task_indices.items()
        }
        
        total_selfins = sum(task_selfins.values())
        target_distribution = {
            task: selfins/total_selfins 
            for task, selfins in task_selfins.items()
        }
        
        if final:
            print(f" sampling result : sample {total_indices}status{iteration}status")
            print(f" distribution : {current_distribution}")
            print(f" distribution : {target_distribution}")
            task_attribution = {task: len(indices) for task, indices in task_indices.items()}
            print(f" task : {task_attribution}")
        else:
            print(f"status{iteration}: distribution : {target_distribution}")
            print(f"status{iteration}: current distribution : {current_distribution}")
    
    def select_samples(self, mode: str = 'progressive') -> list[int]:
        """Implementation helper."""
        print(f" using sampling : {mode}")
        if self.use_soft:
            print(f" sampling , parameter q={self.soft_temp}")
        
        if mode not in self.strategies:
            raise ValueError(f" unknown sampling : {mode}")
        
        return self.strategies[mode].sample()
    
    def get_task_indices(self) -> dict[str, list[int]]:
        """Implementation helper."""
        return self.task_indices
    
    def get_task_overlap_matrix(self) -> dict:
        """Implementation helper."""
        
        task_sets = {task: set(indices) for task, indices in self.task_indices.items()}
        
        
        overlap_count = {t1: {t2: 0 for t2 in self.target_task_names} for t1 in self.target_task_names}
        overlap_ratio = {t1: {t2: 0.0 for t2 in self.target_task_names} for t1 in self.target_task_names}
        
        
        for task1 in self.target_task_names:
            for task2 in self.target_task_names:
                if not task_sets[task1] or not task_sets[task2]:
                    continue  
                    
                if task1 == task2:
                    
                    overlap_count[task1][task2] = len(task_sets[task1])
                    overlap_ratio[task1][task2] = 1.0
                else:
                    
                    intersection = task_sets[task1].intersection(task_sets[task2])
                    overlap_count[task1][task2] = len(intersection)
                    
                    overlap_ratio[task1][task2] = len(intersection) / len(task_sets[task1]) if task_sets[task1] else 0
        
        
        task_counts = {task: len(indices) for task, indices in self.task_indices.items()}
        
        return {
            "overlap_count": overlap_count,
            "overlap_ratio": overlap_ratio,
            "task_counts": task_counts
        }
    
class InfluenceScoreLoader:
    """Implementation helper."""
    
    @staticmethod
    def load_scores(train_file_names: List[str], scores_path: str = None, 
                   output_path: str = "selected_data") -> Dict[str, Any]:
        """Implementation helper."""
        influence_scores = {}
        base_path = scores_path if scores_path is not None else output_path
        
        
        for train_file_name in train_file_names:
            score_path = os.path.join(base_path, f"{train_file_name}_influence")
            if os.path.exists(score_path):
                try:
                    dataset = load_from_disk(score_path)
                    influence_scores[train_file_name] = dataset
                    print(f"status{score_path} loading {train_file_name} influence ")
                except Exception as e:
                    print(f" loading {train_file_name} influence : {e}")
        
        
        if not influence_scores:
            all_scores_path = os.path.join(base_path, "all_influence_scores")
            if os.path.exists(all_scores_path):
                try:
                    influence_scores = load_from_disk(all_scores_path)
                    print(f"status{all_scores_path} loading influence ")
                except Exception as e:
                    print(f" loading influence : {e}")
        
        return influence_scores
    
    @staticmethod
    def load_task_selfins_data(file_path: str = None, scores_path: str = None) -> Optional[Dict]:
        """Implementation helper."""
        if file_path is None and scores_path is not None:
            default_path = os.path.join(scores_path, "task_selfins.pt")
            if os.path.exists(default_path):
                file_path = default_path
                print(f" task self-influence file , using default path : {default_path}")
        
        if file_path is None or not os.path.exists(file_path):
            print(f" task self-influence data file does not exist : {file_path}")
            return None
        
        try:
            import torch
            task_selfins_data = torch.load(file_path)
            print(f" succeeded loading task self-influence data : {len(task_selfins_data)} task ")
            return task_selfins_data
        except Exception as e:
            print(f" loading task self-influence data failed : {e}")
            return None


class DatasetLoader:
    """Implementation helper."""
    
    @staticmethod
    def load_file(file_path: str) -> List[Dict]:
        """Implementation helper."""
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext in ['.json', '.jsonl']:
            return DatasetLoader._load_json_file(file_path, file_ext)
        else:
            return DatasetLoader._load_disk_dataset(file_path)
    
    @staticmethod
    def _load_json_file(file_path: str, file_ext: str) -> List[Dict]:
        """Implementation helper."""
        try:
            if file_ext == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    if isinstance(data, dict) and 'data' in data:
                        data = data['data']
                    else:
                        data = [data]
            else:  
                data = []
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            data.append(json.loads(line))
            
            print(f" loading dataset : {file_path} loading {len(data)}status")
            return data
        except Exception as e:
            print(f" loading dataset : {e}")
            raise
    
    @staticmethod
    def _load_disk_dataset(file_path: str) -> Any:
        """Implementation helper."""
        dataset = load_from_disk(file_path)
        print(f"status{file_path} loading dataset ")
        return dataset


class ThresholdFilter:
    """Assign examples to capability pools using score-based filters.

    Paper reference: main-paper ``sec:cap_attr``.  The ``dominant`` branch
    implements the non-exclusive tolerance rule with threshold ``delta``.
    Other branches are analysis alternatives.
    """
    
    @staticmethod
    def apply_filter(scores: List[float], indices: List[int], threshold_type: str,
                    threshold_value: float, all_task_scores: Dict = None,
                    current_task: str = None, all_selfins_scores: List = None) -> List[int]:
        """Implementation helper."""
        
        indices = ThresholdFilter._filter_anomalous_data(
            indices, all_selfins_scores, all_task_scores)
        
        if threshold_type == 'none':
            return indices
        elif threshold_type == 'absolute':
            return ThresholdFilter._apply_absolute_threshold(scores, indices, threshold_value)
        elif threshold_type == 'relative':
            return ThresholdFilter._apply_relative_threshold(scores, indices, threshold_value)
        elif threshold_type == 'percentile':
            return ThresholdFilter._apply_percentile_threshold(indices, threshold_value)
        elif threshold_type == 'dynamic':
            return ThresholdFilter._apply_dynamic_threshold(scores, indices, threshold_value)
        elif threshold_type == 'dominant':
            return ThresholdFilter._apply_dominant_threshold(
                indices, all_task_scores, current_task, threshold_value)
        
        return indices
    
    @staticmethod
    def _filter_anomalous_data(indices: List[int], all_selfins_scores: List,
                              all_task_scores: Dict) -> List[int]:
        """Implementation helper."""
        if all_selfins_scores is None or all_task_scores is None:
            return indices
        
        filtered_indices = []
        anomalous_indices = []
        
        for idx in indices:
            if all_selfins_scores[idx] == 0:
                all_zero = True
                for task_name, task_scores in all_task_scores.items():
                    if task_scores is not None and task_scores[idx] != 0:
                        all_zero = False
                        break
                if all_zero:
                    anomalous_indices.append(idx)
                    continue
            filtered_indices.append(idx)
        
        # if anomalous_indices:
        
        #     example_indices = anomalous_indices[:10]
        
        #     if len(anomalous_indices) > 10:
        
        
        return filtered_indices
    
    @staticmethod
    def _apply_absolute_threshold(scores: List[float], indices: List[int], 
                                 threshold_value: float) -> List[int]:
        """Implementation helper."""
        return [idx for idx in indices if scores[idx] > threshold_value]
    
    @staticmethod
    def _apply_relative_threshold(scores: List[float], indices: List[int],
                                 threshold_value: float) -> List[int]:
        """Implementation helper."""
        if not indices:
            return []
        max_score = scores[indices[0]]
        min_threshold = max_score * threshold_value
        return [idx for idx in indices if scores[idx] >= min_threshold]
    
    @staticmethod
    def _apply_percentile_threshold(indices: List[int], threshold_value: float) -> List[int]:
        """Implementation helper."""
        if not indices or threshold_value <= 0 or threshold_value >= 100:
            return indices
        count = max(1, int(len(indices) * threshold_value / 100))
        return indices[:count]
    
    @staticmethod
    def _apply_dynamic_threshold(scores: List[float], indices: List[int],
                                threshold_value: float) -> List[int]:
        """Implementation helper."""
        if not indices:
            return []
        all_scores = [scores[idx] for idx in indices]
        mean_score = sum(all_scores) / len(all_scores)
        dynamic_threshold = mean_score * threshold_value
        return [idx for idx in indices if scores[idx] >= dynamic_threshold]
    
    @staticmethod
    def _apply_dominant_threshold(indices: List[int], all_task_scores: Dict,
                                 current_task: str, threshold_value: float) -> List[int]:
        """Apply the capability-attribution tolerance rule from ``sec:cap_attr``.

        Keep example ``z`` in pool ``k`` when
        ``max_i Inf^Traj(z, c_i) - Inf^Traj(z, c_k) <= delta``.
        """
        if not all_task_scores or current_task is None:
            print(" warning : dominantall_task_scorescurrent_task parameter , index ")
            return indices
        
        valid_tasks = [task for task, scores_list in all_task_scores.items() 
                      if scores_list is not None]
        if len(valid_tasks) <= 1:
            print(" warning : task , index dominant")
            return indices
        
        
        sample_count = len(list(all_task_scores.values())[0])
        task_count = len(valid_tasks)
        score_matrix = np.zeros((sample_count, task_count))
        
        current_task_col = None
        for col_idx, task in enumerate(valid_tasks):
            score_matrix[:, col_idx] = all_task_scores[task]
            if task == current_task:
                current_task_col = col_idx
        
        max_scores = np.max(score_matrix, axis=1)
        filtered_indices = [
            idx for idx in indices 
            if idx < len(max_scores) and 
            score_matrix[idx, current_task_col] >= max_scores[idx] - threshold_value
        ]
        
        return filtered_indices


class DataMerger:
    """Implementation helper."""
    
    def __init__(self, train_file_names: List[str], train_files: List[str],
                 target_task_names: List[str], influence_scores: Dict):
        self.train_file_names = train_file_names
        self.train_files = train_files
        self.target_task_names = target_task_names
        self.influence_scores = influence_scores
        
        self.all_train_data = []
        self.file_origins = []
        self.all_tracinf_weighted = {task: [] for task in target_task_names}
        self.all_selfins_weighted = []
    
    def merge_data(self):
        """Implementation helper."""
        for idx, train_file_name in enumerate(self.train_file_names):
            if train_file_name in self.influence_scores:
                current_score_dataset = self.influence_scores[train_file_name]
                
                
                train_file = self.train_files[idx]
                train_dataset = DatasetLoader.load_file(train_file)
                
                
                assert len(current_score_dataset) == len(train_dataset), \
                    f"status{len(current_score_dataset)} vs {len(train_dataset)}"
                
                
                self.all_train_data.extend(train_dataset)
                self.file_origins.extend([idx] * len(train_dataset))
                
                
                if 'selfins_weighted' in current_score_dataset.column_names:
                    self.all_selfins_weighted.extend(current_score_dataset['selfins_weighted'])
                else:
                    self.all_selfins_weighted.extend([0] * len(current_score_dataset))
                
                
                for task in self.target_task_names:
                    weighted_key = f'{task}_weighted'
                    if weighted_key in current_score_dataset.column_names:
                        self.all_tracinf_weighted[task].extend(current_score_dataset[weighted_key])
                    else:
                        self.all_tracinf_weighted[task] = None
                        break
        
        print(f" sample total : {len(self.all_train_data)}")
        return self


class TaskProcessor:
    """Rank and attribute training examples for every capability.

    Paper reference: main-paper ``sec:cap_attr`` and ``sec:budget``;
    Algorithm ``alg:core_exp`` Phases 2 and 3.
    """
    
    def __init__(self, target_task_names: List[str], all_tracinf_weighted: Dict,
                 all_selfins_weighted: List[float]):
        self.target_task_names = target_task_names
        self.all_tracinf_weighted = all_tracinf_weighted
        self.all_selfins_weighted = all_selfins_weighted
        self.target_sorted_indices = {}
    
    def process_tasks(self, threshold_type: str = 'none', threshold_value: float = 0.0) -> Dict[str, List[int]]:
        """Implementation helper."""
        processed_tasks = 0
        total_tasks = len(self.target_task_names)
        
        for target_task in self.target_task_names:
            processed_tasks += 1
            print(f" processing task [{processed_tasks}/{total_tasks}]: {target_task}")
            
            
            if self.all_tracinf_weighted[target_task] is None:
                print(f" warning : training file not found task {target_task} , task ")
                continue
            
            # ``sec:budget`` pool sampling: rank by descending Inf^Traj(z, c_k).
            scores_array = np.array(self.all_tracinf_weighted[target_task])
            sorted_indices = np.argsort(-scores_array).tolist()
            
            
            original_length = len(sorted_indices)
            sorted_indices = ThresholdFilter.apply_filter(
                self.all_tracinf_weighted[target_task],
                sorted_indices,
                threshold_type,
                threshold_value,
                all_task_scores=self.all_tracinf_weighted,
                current_task=target_task if threshold_type == 'dominant' else None,
                all_selfins_scores=self.all_selfins_weighted
            )
            
            # if threshold_type != 'none':
            
            
            #           f"({len(sorted_indices)/original_length*100:.2f}%)")
            # elif original_length != len(sorted_indices):
            
            
            self.target_sorted_indices[target_task] = sorted_indices
        
        if not self.target_sorted_indices:
            raise ValueError(" target task training file not found , unable to ")
        
        return self.target_sorted_indices


class DataSaver:
    """Implementation helper."""
    
    @staticmethod
    def save_task_indices(task_indices: Dict[str, List[int]], output_path: str, 
                         output_filename_base: str):
        """Implementation helper."""
        os.makedirs(output_path, exist_ok=True)
        
        indices_output_path = os.path.join(output_path, f"{output_filename_base}_task_indices.json")
        
        
        serializable_indices = {}
        for task_name, indices in task_indices.items():
            if isinstance(indices, set):
                serializable_indices[task_name] = sorted(list(indices))
            elif isinstance(indices, np.ndarray):
                serializable_indices[task_name] = indices.tolist()
            else:
                serializable_indices[task_name] = list(indices)
        
        with open(indices_output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_indices, f, indent=2)
        
        print(f" task index saving :{indices_output_path}")
    
    @staticmethod
    def save_selected_data(selected_data: List[Dict], original_dataset_size: int,
                          file_ext: str, output_path: str, output_filename: str):
        """Implementation helper."""
        os.makedirs(output_path, exist_ok=True)
        
        full_output_path = os.path.join(output_path, output_filename)
        
        if file_ext == '.json':
            with open(f"{full_output_path}.json", 'w', encoding='utf-8') as f:
                json.dump(selected_data, f, ensure_ascii=False, indent=2)
            print(f" saving {len(selected_data)} sample {full_output_path}.json")
        elif file_ext == '.jsonl':
            with open(f"{full_output_path}.jsonl", 'w', encoding='utf-8') as f:
                for item in selected_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f" saving {len(selected_data)} sample {full_output_path}.jsonl")
        else:
            selected_dataset = Dataset.from_dict({
                k: [item[k] for item in selected_data]
                for k in selected_data[0].keys()
            })
            selected_dataset.save_to_disk(full_output_path)
            print(f" saving {len(selected_data)} sample {full_output_path}")
        
        print(f" task completed : selection {len(selected_data)} sample , source dataset {len(selected_data)/original_dataset_size*100:.2f}%")
    
    @staticmethod
    def save_grouped_data(all_train_data: List, task_indices: Dict[str, List[int]],
                        group_config: List[List[str]], mix_ratio: float,
                        output_path: str, output_filename_base: str,
                        file_ext: str = '.jsonl'):
        """Materialize ordered curriculum phases with replay.

        Paper reference: main-paper ``sec:curation`` and Algorithm
        ``alg:core_exp`` Phase 3.  ``group_config`` supplies the capability
        order inferred from stage-wise self-influence growth; ``mix_ratio`` is
        the replay fraction ``rho``.  Earlier phases remain in the history, so
        replay is carried forward across later phases.
        """
        os.makedirs(output_path, exist_ok=True)
        
        print(f"\n starting grouping data saving , ratio : {mix_ratio}")
        print(f" grouping : {group_config}")
        
        def collect_group_data(group_tasks: List[str]) -> tuple:
            """Implementation helper."""
            current_task_data = {}
            current_group_indices = set()
            
            for task_name in group_tasks:
                if task_name in task_indices:
                    task_data = [all_train_data[i] for i in task_indices[task_name]]
                    current_task_data[task_name] = task_data
                    current_group_indices.update(task_indices[task_name])
                    print(f" task {task_name}: {len(task_indices[task_name])} sample ")
                else:
                    print(f" warning : task {task_name} not found ")
                    current_task_data[task_name] = []
            
            current_group_data = [all_train_data[i] for i in current_group_indices]
            print(f" current sample : {len(current_group_data)}")
            
            return current_group_data, current_task_data

        def add_mixed_data(mixed_data: List, group_task_data_history: List) -> tuple:
            """Add the rho-fraction replay stream from preceding phases."""
            mixed_from_previous = 0
            mix_details = []
            
            for prev_group_idx, prev_group_task_data in enumerate(group_task_data_history):
                print(f" starting {prev_group_idx + 1} data :")
                group_mix_detail = {}
                
                for prev_task_name, prev_task_data in prev_group_task_data.items():
                    if prev_task_data:
                        mix_count = max(1, int(len(prev_task_data) * mix_ratio))
                        sampled_task_data = random.sample(prev_task_data, 
                                                        min(mix_count, len(prev_task_data)))
                        
                        mixed_data.extend(sampled_task_data)
                        mixed_from_previous += len(sampled_task_data)
                        group_mix_detail[prev_task_name] = len(sampled_task_data)
                        
                        print(f" task {prev_task_name}status{len(sampled_task_data)} sample "
                            f"status{len(prev_task_data)} , ratio {len(sampled_task_data)/len(prev_task_data):.4f})")
                
                if group_mix_detail:
                    mix_details.append((prev_group_idx + 1, group_mix_detail))
            
            
            random.shuffle(mixed_data)
            
            return mixed_data, mix_details, mixed_from_previous

        def generate_group_filename(group_idx: int, group_tasks: List[str]) -> str:
            """Implementation helper."""
            group_filename = f"{output_filename_base}_group{group_idx + 1}"
            
            group_tasks_str = "_".join(group_tasks)
            if len(group_tasks_str) > 50:  
                group_tasks_str = f"{len(group_tasks)}tasks"
            group_filename += f"_{group_tasks_str}"
            
            return group_filename

        def calculate_group_statistics(group_idx: int, group_tasks: List[str], 
                                    original_samples: int, final_samples: int, 
                                    mix_details: List) -> Dict:
            """Implementation helper."""
            
            task_breakdown = {}
            total_original = 0
            for task in group_tasks:
                if task in task_indices:
                    task_count = len(task_indices[task])
                    task_breakdown[task] = task_count
                    total_original += task_count
                else:
                    task_breakdown[task] = 0
            
            
            mixed_from_previous_detail = {}
            mixed_from_previous_total = 0
            for prev_group_idx, group_mix in mix_details:
                mixed_from_previous_detail[f"group_{prev_group_idx}"] = group_mix
                mixed_from_previous_total += sum(group_mix.values())
            
            return {
                "group_index": group_idx + 1,
                "tasks": group_tasks,
                "original_samples": total_original,
                "original_task_breakdown": task_breakdown,
                "mixed_from_previous_total": mixed_from_previous_total,
                "mixed_from_previous_detail": mixed_from_previous_detail,
                "final_samples": final_samples,
                "expansion_ratio": final_samples / total_original if total_original > 0 else 0
            }

        def print_group_info(group_idx: int, original_count: int, mixed_count: int, 
                            group_filename: str):
            """Implementation helper."""
            total_count = original_count + mixed_count
            print(f"status{group_idx + 1} sample : {total_count}")
            print(f" sample : {original_count}")
            print(f" sample : {mixed_count}")
            print(f" saving path : {os.path.join(output_path, group_filename + file_ext)}")

        def save_group_config(group_statistics: List, all_group_data_ordered: List,
                            combined_filename: str) -> str:
            """Implementation helper."""
            config_info = {
                "group_config": group_config,
                "mix_ratio": mix_ratio,
                "mix_strategy": "by_task",
                "group_statistics": group_statistics,
                "combined_file_info": {
                    "filename": f"{combined_filename}{file_ext}",
                    "total_samples": len(all_group_data_ordered),
                    "group_sample_breakdown": [stat["final_samples"] for stat in group_statistics]
                }
            }
            
            config_path = os.path.join(output_path, f"{output_filename_base}_group_config.json")
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_info, f, indent=2, ensure_ascii=False)
            
            return config_path

        def print_final_summary(group_statistics: List, all_group_data_ordered: List, 
                            combined_filename: str):
            """Implementation helper."""
            print(f"\n grouping data saving : {combined_filename}{file_ext}")
            print(f" file sample : {len(all_group_data_ordered)}")
            
            print(f"\n=== task grouping data ===")
            for stats in group_statistics:
                print(f"status{stats['group_index']}status{', '.join(stats['tasks'])}):")
                print(f" sample : {stats['original_samples']}")
                
                
                for task, count in stats['original_task_breakdown'].items():
                    if count > 0:
                        print(f"    {task}: {count}")
                
                
                if stats['mixed_from_previous_detail']:
                    print(f" sample total : {stats['mixed_from_previous_total']}")
                    for prev_group, task_mix in stats['mixed_from_previous_detail'].items():
                        print(f"status{prev_group}:")
                        for task, count in task_mix.items():
                            if count > 0:
                                print(f"      {task}: {count}")
                
                print(f" sample : {stats['final_samples']}")
                print(f" ratio : {stats['expansion_ratio']:.2f}x")
                print()
            
            
            print(f"=== file ===")
            print(f" file : {combined_filename}{file_ext}")
            print(f" sample : {len(all_group_data_ordered):,}")
            
            cumulative_count = 0
            for i, stats in enumerate(group_statistics):
                group_count = stats['final_samples']
                print(f"status{i+1}status{group_count:,} sample (: {cumulative_count:,} - {cumulative_count + group_count - 1:,})")
                cumulative_count += group_count

        
        group_task_data_history = []  
        all_group_data_ordered = []   
        group_statistics = []         
        
        for group_idx, group_tasks in enumerate(group_config):
            print(f"\n processing {group_idx + 1}status{group_tasks}")
            
            
            current_group_data, current_task_data = collect_group_data(group_tasks)
            
            
            mixed_data, mix_details, mixed_from_previous = add_mixed_data(
                current_group_data.copy(), group_task_data_history)
            
            
            group_filename = generate_group_filename(group_idx, group_tasks)
            
            DataSaver.save_selected_data(
                mixed_data, len(all_train_data), file_ext, output_path, group_filename)
            
            
            group_stat = calculate_group_statistics(
                group_idx, group_tasks, len(current_group_data), 
                len(mixed_data), mix_details)
            group_statistics.append(group_stat)
            
            
            group_task_data_history.append(current_task_data)
            all_group_data_ordered.extend(mixed_data)
            
            
            print_group_info(group_idx, len(current_group_data), mixed_from_previous, group_filename)
        
        
        combined_filename = f"{output_filename_base}_all_groups_combined"
        DataSaver.save_selected_data(
            all_group_data_ordered, len(all_train_data), file_ext, output_path, combined_filename)
        
        config_path = save_group_config(group_statistics, all_group_data_ordered, combined_filename)
        
        print_final_summary(group_statistics, all_group_data_ordered, combined_filename)
        
        return config_path

    @staticmethod
    def save_selected_data_by_types(all_train_data: List, support_indices: List[int],
                                   task_indices: Dict[str, List[int]], file_origins: List[int],
                                   save_modes: List[str], train_files: List[str],
                                   train_file_names: List[str], output_path: str,
                                   output_filename_base: str, 
                                   group_config: List[List[str]] = None,
                                   mix_ratio: float = 1/256):
        """Implementation helper."""
        
        if group_config and 'grouped' in save_modes:
            file_ext = os.path.splitext(train_files[0])[1].lower()
            DataSaver.save_grouped_data(
                all_train_data, task_indices, group_config, mix_ratio,
                output_path, output_filename_base, file_ext
            )

        
        if 'combined' in save_modes or 'all' in save_modes:
            all_selected_data = [all_train_data[i] for i in support_indices]
            file_ext = os.path.splitext(train_files[0])[1].lower()
            
            DataSaver.save_selected_data(
                all_selected_data, len(all_train_data), file_ext,
                output_path, output_filename_base
            )
        
        
        if 'task' in save_modes or 'all' in save_modes:
            for task_name, task_specific_indices in task_indices.items():
                task_selected_data = [all_train_data[i] for i in task_specific_indices]
                
                if task_selected_data:
                    file_ext = os.path.splitext(train_files[0])[1].lower()
                    task_output_name = f"{task_name}_{output_filename_base}"
                    
                    DataSaver.save_selected_data(
                        task_selected_data, len(all_train_data), file_ext,
                        output_path, task_output_name
                    )
                    print(f" task {task_name} saving {len(task_selected_data)} sample ")
        
        
        if 'file' in save_modes or 'all' in save_modes:
            file_to_indices = {}
            for idx in support_indices:
                file_idx = file_origins[idx]
                if file_idx not in file_to_indices:
                    file_to_indices[file_idx] = []
                file_to_indices[file_idx].append(idx)
            
            for file_idx, indices in file_to_indices.items():
                file_name = train_file_names[file_idx]
                file_selected_data = [all_train_data[i] for i in indices]
                
                if file_selected_data:
                    file_ext = os.path.splitext(train_files[file_idx])[1].lower()
                    file_output_name = f"{file_name}_{output_filename_base}"
                    
                    DataSaver.save_selected_data(
                        file_selected_data,
                        len([i for i in file_origins if i == file_idx]),
                        file_ext, output_path, file_output_name
                    )


class TaskWeightParser:
    """Implementation helper."""
    
    @staticmethod
    def parse_weights(task_weights_str: str) -> Dict[str, float]:
        """Implementation helper."""
        task_weights = {}
        if task_weights_str:
            try:
                for item in task_weights_str.split(','):
                    task, weight = item.split(':')
                    task_weights[task] = float(weight)
                print(f" using task : {task_weights}")
            except Exception as e:
                print(f" parse task : {e}")
                print(" using task default ")
        return task_weights


class ResultManager:
    """Implementation helper."""

    @staticmethod
    def compute_shared_breakdown(task_indices: Dict[str, list[int]]) -> dict:
        """Implementation helper."""
        task_sets = {t: set(idxs) for t, idxs in task_indices.items()}
        all_tasks = list(task_sets.keys())
        
        membership = Counter()
        for s in task_sets.values():
            membership.update(s)

        per_task = {}
        for t in all_tasks:
            s = task_sets[t]
            
            exclusive = {i for i in s if membership[i] == 1}
            
            with_other_only = {}
            for o in all_tasks:
                if o == t:
                    continue
                pair_only = {i for i in (s & task_sets[o]) if membership[i] == 2}
                with_other_only[o] = {
                    "count": len(pair_only)
                    
                }
            
            with_multi = {i for i in s if membership[i] >= 3}

            per_task[t] = {
                "exclusive_count": len(exclusive),
                # "exclusive_indices": sorted(exclusive),
                "with_other_only": with_other_only,
                "with_multi_count": len(with_multi),
                # "with_multi_indices": sorted(with_multi),
                "total": len(s)
            }

        
        combo_counts = {}
        for r in range(2, min(4, len(all_tasks) + 1)):  
            for combo in combinations(all_tasks, r):
                inter = set.intersection(*(task_sets[x] for x in combo))
                
                only_combo = {i for i in inter if membership[i] == r}
                combo_counts["&".join(combo)] = {
                    "count": len(only_combo)
                    # "indices": sorted(only_combo)
                }

        return {
            "per_task": per_task,
            "combo_counts": combo_counts
        }

    @staticmethod
    def _save_shared_breakdown_json(shared_info: dict, output_path: str, filename_base: str) -> str:
        os.makedirs(output_path, exist_ok=True)
        outp = os.path.join(output_path, f"{filename_base}_shared_breakdown.json")
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(shared_info, f, ensure_ascii=False, indent=2)
        print(f" saving : {outp}")
        return outp
    
    @staticmethod
    def display_task_overlap_matrix(overlap_matrix, task_names):
        """Implementation helper."""
        print("\n===== task data =====")
        
        
        print(" task data :")
        for task, count in overlap_matrix["task_counts"].items():
            print(f"{task}: {count}")
        
        
        print("\n data ():")
        
        header = "Task".ljust(15)
        for task in task_names:
            header += task.ljust(12)
        print(header)
        
        
        for task1 in task_names:
            row = task1.ljust(15)
            for task2 in task_names:
                overlap = overlap_matrix["overlap_count"][task1][task2]
                row += str(overlap).ljust(12)
            print(row)
        
        
        print("\n data ratio ( ratio ):")
        
        header = "Task".ljust(15)
        for task in task_names:
            header += task.ljust(12)
        print(header)
        
        
        for task1 in task_names:
            row = task1.ljust(15)
            for task2 in task_names:
                overlap_pct = overlap_matrix["overlap_ratio"][task1][task2] * 100
                row += f"{overlap_pct:.1f}%".ljust(12)
            print(row)
    
    @staticmethod
    def generate_comprehensive_report(args, overlap_matrix, task_indices, total_samples, 
                                    selected_samples, output_path, filename_base,
                                    target_sorted_indices=None, all_tracinf_weighted=None):
        """Implementation helper."""
        print(" generating result ...")
        
        
        summary = ResultManager._create_basic_summary(
            args, overlap_matrix, task_indices, total_samples, selected_samples)
        
        
        excel_path = ResultManager._save_overlap_analysis(
            overlap_matrix, args.target_task_names, output_path, filename_base)
        
        
        summary_path = ResultManager._save_summary_json(summary, output_path, filename_base)
        
        
        text_report_path = ResultManager._generate_basic_text_report(summary, output_path, filename_base)
        
        
        shared_info = ResultManager.compute_shared_breakdown(task_indices)
        shared_json_path = ResultManager._save_shared_breakdown_json(shared_info, output_path, filename_base)

        
        ResultManager._print_basic_statistics(summary)
        
        return {
            "summary_json": summary_path,
            "text_report": text_report_path,
            "excel_analysis": excel_path,
            "shared_breakdown_json": shared_json_path
        }
    
    @staticmethod
    def _create_basic_summary(args, overlap_matrix, task_indices, total_samples, selected_samples):
        """Implementation helper."""
        summary = {
            "experiment_info": {
                "timestamp": ResultManager._get_timestamp(),
                "sampling_mode": args.sampling_mode,
                "threshold_type": args.threshold_type,
                "threshold_value": args.threshold_value,
                "soft_sampling": args.soft_temp > 0,
                "soft_temperature": args.soft_temp if args.soft_temp > 0 else None,
                "total_input_samples": total_samples,
                "selected_samples": selected_samples,
                "selection_ratio": selected_samples / total_samples if total_samples > 0 else 0,
                "target_tasks": args.target_task_names,
                "random_seed": args.seed,
                "save_modes": args.save_mode
            },
            "task_statistics": {},
            "overlap_statistics": {}
        }
        
        
        for task, indices in task_indices.items():
            summary["task_statistics"][task] = {
                "selected_count": len(indices),
                "percentage": len(indices) / selected_samples * 100 if selected_samples > 0 else 0
            }

        
        task_sets = {task: set(indices) for task, indices in task_indices.items()}
        membership = Counter()
        for s in task_sets.values():
            membership.update(s)
        for task, s in task_sets.items():
            non_shared_count = sum(1 for idx in s if membership[idx] == 1)
            selected_count = summary["task_statistics"][task]["selected_count"]
            summary["task_statistics"][task]["non_shared_count"] = non_shared_count
            summary["task_statistics"][task]["non_shared_ratio"] = (
                non_shared_count / selected_count * 100 if selected_count > 0 else 0
            )
        
        
        overlap_values = []
        for task1 in args.target_task_names:
            for task2 in args.target_task_names:
                if task1 != task2:
                    overlap_values.append(overlap_matrix["overlap_ratio"][task1][task2])
        
        if overlap_values:
            summary["overlap_statistics"] = {
                "average_overlap_ratio": np.mean(overlap_values),
                "max_overlap_ratio": max(overlap_values),
                "min_overlap_ratio": min(overlap_values),
                "total_unique_samples": len(set().union(*[set(indices) for indices in task_indices.values()])),
                "redundancy_ratio": (selected_samples - len(set().union(*[set(indices) for indices in task_indices.values()]))) / selected_samples if selected_samples > 0 else 0
            }
        
        return summary
    
    @staticmethod
    def _save_overlap_analysis(overlap_matrix, task_names, output_path, filename_base):
        """Implementation helper."""
        os.makedirs(output_path, exist_ok=True)
        
        
        excel_path = os.path.join(output_path, f"{filename_base}_overlap_analysis.xlsx")
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            
            task_counts = overlap_matrix["task_counts"]
            counts_df = pd.DataFrame({
                'Task': list(task_counts.keys()),
                'Sample Count': list(task_counts.values())
            })
            counts_df.to_excel(writer, sheet_name='Task Counts', index=False)
            
            
            overlap_count = overlap_matrix["overlap_count"]
            count_matrix = []
            for task1 in task_names:
                row = [overlap_count[task1].get(task2, 0) for task2 in task_names]
                count_matrix.append(row)
            
            count_df = pd.DataFrame(count_matrix, index=task_names, columns=task_names)
            count_df.to_excel(writer, sheet_name='Overlap Count')
            
            
            overlap_ratio = overlap_matrix["overlap_ratio"]
            ratio_matrix = []
            for task1 in task_names:
                row = [overlap_ratio[task1].get(task2, 0) for task2 in task_names]
                ratio_matrix.append(row)
            
            ratio_df = pd.DataFrame(ratio_matrix, index=task_names, columns=task_names)
            ratio_df_pct = ratio_df.map(lambda x: f"{x*100:.1f}%")
            ratio_df_pct.to_excel(writer, sheet_name='Overlap Percentage')
            ratio_df.to_excel(writer, sheet_name='Overlap Ratio Raw')
        
        
        heatmap_path = ResultManager._save_overlap_heatmap(overlap_matrix, task_names, output_path, filename_base)
        
        print(f" analyzing saving : {excel_path}")
        print(f" saving : {heatmap_path}")
        
        return excel_path
    
    @staticmethod
    def _save_overlap_heatmap(overlap_matrix, task_names, output_path, filename_base):
        """Implementation helper."""
        
        overlap_ratio = overlap_matrix["overlap_ratio"]
        ratio_matrix = []
        for task1 in task_names:
            row = [overlap_ratio[task1].get(task2, 0) for task2 in task_names]
            ratio_matrix.append(row)
        
        
        ratio_df = pd.DataFrame(ratio_matrix, index=task_names, columns=task_names)
        
        
        plt.figure(figsize=(10, 8))
        
        
        sns.heatmap(ratio_df, annot=True, cmap="YlGnBu", fmt=".2f", 
                   linewidths=.5, cbar_kws={"label": "Overlap Ratio"})
        
        plt.title("Task Data Overlap Ratio")
        plt.tight_layout()
        
        
        file_path = os.path.join(output_path, f"{filename_base}_overlap_heatmap.png")
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        return file_path
    
    @staticmethod
    def _save_summary_json(summary, output_path, filename_base):
        """Implementation helper."""
        summary_path = os.path.join(output_path, f"{filename_base}_summary.json")
        os.makedirs(output_path, exist_ok=True)
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=ResultManager._json_serializer)
        print(f" data saving : {summary_path}")
        return summary_path
        
    @staticmethod
    def _json_serializer(obj):
        """Implementation helper."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    
    @staticmethod
    def _generate_basic_text_report(summary, output_path, filename_base):
        """Implementation helper."""
        report_path = os.path.join(output_path, f"{filename_base}_report.txt")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write(" support data selection \n")
            f.write("="*60 + "\n\n")
            
            
            exp_info = summary["experiment_info"]
            f.write(":\n")
            f.write("-"*30 + "\n")
            f.write(f"status{exp_info['timestamp']}\n")
            f.write(f" sampling : {exp_info['sampling_mode']}\n")
            f.write(f"status{exp_info['threshold_type']}\n")
            f.write(f"status{exp_info['threshold_value']}\n")
            f.write(f" sampling : {'Implementation detail.' if exp_info['soft_sampling'] else 'Implementation detail.'}\n")
            if exp_info['soft_sampling']:
                f.write(f" sampling : {exp_info['soft_temperature']}\n")
            f.write(f" random seed : {exp_info['random_seed']}\n")
            f.write(f" target task : {', '.join(exp_info['target_tasks'])}\n")
            f.write(f" saving : {', '.join(exp_info['save_modes'])}\n\n")
            
            
            f.write(" data :\n")
            f.write("-"*30 + "\n")
            f.write(f" input sample total : {exp_info['total_input_samples']:,}\n")
            f.write(f" selection sample total : {exp_info['selected_samples']:,}\n")
            f.write(f" selection ratio : {exp_info['selection_ratio']*100:.2f}%\n\n")
            
            
            f.write(" task :\n")
            f.write("-"*30 + "\n")
            for task, stats in summary["task_statistics"].items():
                sel = stats['selected_count']
                pct = stats['percentage']
                ns = stats.get('non_shared_count', 0)
                ns_pct = stats.get('non_shared_ratio', 0)
                f.write(f"{task}: {sel:,} ({pct:.2f}%),: {ns:,} ({ns_pct:.2f}%)\n")
            
            
            if summary["overlap_statistics"]:
                f.write("\n:\n")
                f.write("-"*30 + "\n")
                overlap_stats = summary["overlap_statistics"]
                f.write(f"status{overlap_stats['average_overlap_ratio']*100:.2f}%\n")
                f.write(f"status{overlap_stats['max_overlap_ratio']*100:.2f}%\n")
                f.write(f"status{overlap_stats['min_overlap_ratio']*100:.2f}%\n")
                f.write(f" sample : {overlap_stats['total_unique_samples']:,}\n")
                f.write(f"status{overlap_stats['redundancy_ratio']*100:.2f}%\n")
            
            f.write("\n" + "="*60 + "\n")
        
        print(f" saving : {report_path}")
        return report_path
    
    @staticmethod
    def _print_basic_statistics(summary):
        """Implementation helper."""
        exp_info = summary["experiment_info"]
        
        print("\n" + "="*50)
        print("Implementation detail.")
        print("-"*25)
        print(f" sampling : {exp_info['sampling_mode']}")
        print(f" sample : {exp_info['total_input_samples']:,}")
        print(f" selection sample : {exp_info['selected_samples']:,} ({exp_info['selection_ratio']*100:.2f}%)")
        
        
        print(f"\n task distribution :")
        for task, stats in summary["task_statistics"].items():
            sel = stats['selected_count']
            pct = stats['percentage']
            ns = stats.get('non_shared_count', 0)
            ns_pct = stats.get('non_shared_ratio', 0)
            print(f"  {task}: {sel:,} ({pct:.1f}%) | : {ns:,} ({ns_pct:.1f}%)")
        
        
        if summary["overlap_statistics"]:
            overlap_stats = summary["overlap_statistics"]
            print(f"\n:")
            print(f"status{overlap_stats['average_overlap_ratio']*100:.2f}%")
            print(f" sample : {overlap_stats['total_unique_samples']:,}")
            print(f"status{overlap_stats['redundancy_ratio']*100:.2f}%")
        
        print("="*50)


    @staticmethod
    def _get_timestamp():
        """Implementation helper."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse_mix_ratio(ratio_str: str) -> float:
    """
    
        
        
        parse_mix_ratio("1/128") -> 0.0078125
        parse_mix_ratio("0.01") -> 0.01
        parse_mix_ratio("1/256") -> 0.00390625
    
"""
    try:
        
        if '/' not in ratio_str:
            return float(ratio_str)
        
        
        parts = ratio_str.split('/')
        if len(parts) != 2:
            raise ValueError(f"status{ratio_str}")
        
        numerator = float(parts[0])
        denominator = float(parts[1])
        
        if denominator == 0:
            raise ValueError("0")
        
        result = numerator / denominator
        print(f" parse ratio : {ratio_str} = {result}")
        return result
        
    except Exception as e:
        print(f" parse ratio failed : {ratio_str}, error : {e}")
        print(" using default : 1/256 = 0.00390625")
        return 1/256
    

def parse_args():
    """Implementation helper."""
    argparser = argparse.ArgumentParser(
        description=' based on influence selection training data script ')
    argparser.add_argument('--train_file_names', type=str, nargs='+',
                           help=' file path ')
    argparser.add_argument('--train_files', type=str, nargs='+',
                           help=' file training file path ')
    argparser.add_argument('--target_task_names', type=str, nargs='+',
                           help=' target task ')
    argparser.add_argument('--output_path', type=str, default="selected_data",
                           help=' output path ')
    argparser.add_argument('--scores_path', type=str, default=None,
                           help=' influence file path ')
    argparser.add_argument('--max_samples', type=int, default=None,
                           help=' sample ')
    argparser.add_argument('--percentage', type=float, default=None,
                           help=' selection data ')
    argparser.add_argument('--threshold_type', type=str, default='none',
                           choices=['none', 'absolute', 'relative', 'dynamic', 'percentile', 'dominant'],
                           help=' using : none (no threshold), absolute (exact value), '
                                'relative (percentage), dynamic (based on distribution), percentile (keep top N%), '
                                'dominant (keep samples where this task has highest score among all tasks)')
    argparser.add_argument('--threshold_value', type=float, default=0.0,
                           help=',threshold_type')
    argparser.add_argument('--sampling_mode', type=str, default='distmatch',
                           choices=['progressive', 'gap_prop', 'distmatch', 'oneshot', 'target_selfins', 'pool_selfins'],
                           help=' sampling : progressive (progressive by self-influence), '
                                'gap_prop (gap proportional), distmatch (distribution matching), '
                                'oneshot (proportional single pass), target_selfins (use pre-computed task selfins), '
                                'pool_selfins (use task pool self-influence sum)')
    argparser.add_argument('--task_selfins_file', type=str, default=None,
                           help='comp_score.py saving task self-influence data file path ')
    argparser.add_argument('--soft_temp', type=float, default=0.0,
                           help=' sampling parameter (q). configure 0 sampling .Smaller positive values make distribution more peaked.')
    argparser.add_argument('--save_mode', nargs='+', default=['combined'],
                          choices=['combined', 'task', 'file', 'all', 'grouped'],
                          help=' data saving : combined (merge all data), task (by task), file (by file), all (all modes)')
    argparser.add_argument('--task_weights', type=str, default=None,
                           help=' task ,"task1:weight1,task2:weight2,..."')
    argparser.add_argument("--seed", type=int, default=42,
                           help=" random seed ")

    
    argparser.add_argument('--group_config', type=str, default=None,
                           help=' grouping ,"cluster1,cluster2;cluster0", task ')
    argparser.add_argument('--mix_ratio', type=str, default='1/256',
                           help=' data ratio , default 1/256')
    
    args = argparser.parse_args()
    args.mix_ratio = parse_mix_ratio(args.mix_ratio)
    return args


def main():
    """Implementation helper."""
    args = parse_args()
    
    
    set_random_seed(args.seed)
    
    
    assert len(args.train_file_names) == len(args.train_files)
    assert args.percentage is not None or args.max_samples is not None
    
    
    print("1. loading influence ...")
    influence_scores = InfluenceScoreLoader.load_scores(
        args.train_file_names, args.scores_path, args.output_path)
    if not influence_scores:
        raise ValueError(" not found influence . comp_score.py.")
    
    
    print("2. loading task self-influence data ...")
    task_selfins_data = None
    if args.sampling_mode == 'target_selfins':
        task_selfins_data = InfluenceScoreLoader.load_task_selfins_data(
            args.task_selfins_file, args.scores_path)
    
    
    total_samples = sum(len(dataset) for dataset in influence_scores.values())
    if args.percentage is not None:
        args.max_samples = int(args.percentage * total_samples)
        DATA_AMOUNT = f"p{args.percentage}"
    else:
        DATA_AMOUNT = f"num{args.max_samples}"
    
    
    print("3. training data ...")
    merger = DataMerger(args.train_file_names, args.train_files, 
                       args.target_task_names, influence_scores)
    merger.merge_data()
    
    
    print("4. processing target task ...")
    processor = TaskProcessor(args.target_task_names, merger.all_tracinf_weighted,
                             merger.all_selfins_weighted)
    target_sorted_indices = processor.process_tasks(args.threshold_type, args.threshold_value)
    
    
    print("5. parse task ...")
    task_weights = TaskWeightParser.parse_weights(args.task_weights)
    
    
    print("6. execute sampling ...")
    selector = DataSelector(
        score=merger.all_selfins_weighted,
        target_task_names=args.target_task_names,
        task_sorted_indices=target_sorted_indices,
        max_samples=args.max_samples,
        use_soft=args.soft_temp > 0,
        soft_temp=args.soft_temp,
        task_tracinf_scores=merger.all_tracinf_weighted,
        task_weights=task_weights,
        task_selfins_data=task_selfins_data
    )
    
    support_indices = selector.select_samples(args.sampling_mode)
    task_indices = selector.get_task_indices()
    overlap_matrix = selector.get_task_overlap_matrix()
        
    
    output_filename_base = f"all_files_{args.sampling_mode}"
    if args.soft_temp > 0:
        output_filename_base += f"_soft_q{args.soft_temp}"
    if args.threshold_type != 'none':
        output_filename_base += f"_{args.threshold_type}{args.threshold_value}"
    output_filename_base += f"_{DATA_AMOUNT}"
    
    
    
    group_config = None
    if 'grouped' in args.save_mode and args.group_config:
        group_config = GroupConfigParser.parse_group_config(args.group_config)
        if group_config:
            is_valid = GroupConfigParser.validate_group_config(
                group_config, args.target_task_names)
            if not is_valid:
                print(" grouping validation failed , using default saving ")
                group_config = None

    print("7. saving result ...")
    DataSaver.save_task_indices(task_indices, args.output_path, output_filename_base)
    DataSaver.save_selected_data_by_types(
        merger.all_train_data, support_indices, task_indices, merger.file_origins,
        args.save_mode, args.train_files, args.train_file_names,
        args.output_path, output_filename_base,
        group_config=group_config,
        mix_ratio=args.mix_ratio 
    )
    
    
    print("8. generating ...")
    # ResultManager.display_task_overlap_matrix(overlap_matrix, args.target_task_names)
    ResultManager.generate_comprehensive_report(
        args, overlap_matrix, task_indices, total_samples, len(support_indices),
        args.output_path, output_filename_base,
        target_sorted_indices=target_sorted_indices, all_tracinf_weighted=merger.all_tracinf_weighted
   
    )
    
    print(" support data selection completed !")


if __name__ == "__main__":
    main()

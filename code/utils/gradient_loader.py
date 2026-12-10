"""Load and aggregate the trajectory features used by MONA.

Paper references:
    - Main paper, "Intrinsic Capability Discovery via Dynamics"
      (``sec:discovery``).
    - Technical appendix, Algorithm ``alg:core_exp``, Phase 1.

Method-specific behavior in this module is the normalized checkpoint-weighted
aggregation of target-task update features.  Parsing, sampling, and file I/O
helpers are general experiment infrastructure.
"""
import os
import re
import json
import logging
import torch
import numpy as np
from typing import Dict, List, Tuple, Union, Optional, Any
from .utils import merge_and_normalize_info, merge_info

logger = logging.getLogger(__name__)

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

def load_gradients(path: str, prefix: str = "grads", device: Optional[torch.device] = None, normalize: bool = True) -> torch.Tensor:
    """Implementation helper."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        if os.path.isdir(path):
            if normalize:
                gradients = merge_and_normalize_info(path, prefix=prefix)
            else:
                gradients = merge_info(path, prefix=prefix, normalize_data=False)
        else:
            gradients = torch.load(path)
        
        if not torch.is_tensor(gradients):
            gradients = torch.tensor(gradients)
        
        return gradients.to(device).float()
    except Exception as e:
        logger.error("Error loading gradients from %s: %s", path, e)
        raise ValueError(f"Failed to load gradients from {path}: {str(e)}")

def load_task_groups(task_groups_file: str) -> Dict[str, List[str]]:
    """Implementation helper."""
    if not os.path.exists(task_groups_file):
        logger.error("Task groups file %s does not exist", task_groups_file)
        return {}
        
    try:
        with open(task_groups_file, 'r', encoding='utf-8') as f:
            task_groups = json.load(f)
        logger.info("Loaded task groups from %s: %s", task_groups_file, task_groups)
        return task_groups
    except Exception as e:
        logger.error("Failed to load task groups from %s: %s", task_groups_file, e)
        return {}

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

def group_tasks(task_names: List[str], task_groups: Optional[Dict[str, List[str]]] = None) -> List[Tuple[str, List[str]]]:
    """Implementation helper."""
    if task_groups:
        task_to_group = {}
        grouped_tasks = []
        for group_name, tasks in task_groups.items():
            filtered_tasks = [task for task in tasks if task in task_names]
            if filtered_tasks:
                grouped_tasks.append((group_name, filtered_tasks))
                for task in filtered_tasks:
                    task_to_group[task] = group_name
        
        ungrouped_tasks = [task for task in task_names if task not in task_to_group]
        for task in ungrouped_tasks:
            grouped_tasks.append((task, [task]))
            
        return grouped_tasks
    
    task_groups = {}
    for task in task_names:
        match = re.match(r'^([^-]+)-', task)
        if match:
            prefix = match.group(1)
            if prefix not in task_groups:
                task_groups[prefix] = []
            task_groups[prefix].append(task)
        else:
            if task not in task_groups:
                task_groups[task] = [task]
    
    grouped_tasks = []
    for prefix, tasks in task_groups.items():
        if len(tasks) > 1:
            grouped_tasks.append((prefix, tasks))
        else:
            grouped_tasks.append((tasks[0], tasks))
    
    return grouped_tasks

def prepare_task_groups(task_names: List[str], group_tasks_flag: bool = False, 
                        task_groups_file: Optional[str] = None) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    
    Args:
        
    Returns:
        tuple: (task_names_list, task_groups_dict)
    
"""
    if group_tasks_flag:
        custom_task_groups = None
        if task_groups_file and os.path.exists(task_groups_file):
            custom_task_groups = load_task_groups(task_groups_file)
        
        grouped_tasks = group_tasks(task_names, custom_task_groups)
        logger.info("Tasks grouped as: %s", grouped_tasks)
        
        group_names = [group_name for group_name, _ in grouped_tasks]
        task_groups_dict = {group_name: tasks for group_name, tasks in grouped_tasks}
        
        return group_names, task_groups_dict
    else:
        task_groups_dict = {task: [task] for task in task_names}
        return task_names, task_groups_dict
    
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

class GradientDataLoader:
    """
    
    Paper reference: ``sec:discovery`` defines the normalized stage weights
    and the weighted target-task trajectory.  This loader applies those
    weights before task-level aggregation in ``cluster_capability.py``.
    
"""
    
    def __init__(self, 
                 validation_path_template: str,
                 base_dir: Optional[str] = None,
                 normalize: bool = True,
                 device: Optional[str] = None):
        """Implementation helper."""
        self.validation_path_template = validation_path_template
        self.base_dir = base_dir
        self.normalize = normalize
        self.device = device or "cpu"
        
        logger.info(f" gradient data loading ")
        logger.info(f" path : {validation_path_template}")
        logger.info(f" directory : {base_dir}")
        logger.info(f"status{normalize}")

    def collect_gradients(self,
                         task_names: List[str], 
                         ckpts: List[Union[str, int]], 
                         checkpoint_weights: Optional[List[float]] = None,
                         analyze_ckpts: Optional[List[str]] = None,
                         task_groups: Optional[Dict[str, List[str]]] = None,
                         load_selfins: bool = False) -> Dict:
        """
        Paper reference: main-paper ``sec:discovery`` and Algorithm
        ``alg:core_exp`` Phase 1. ``checkpoint_weights`` represents the
        normalized stage weights ``omega_i``.
        
        Args:
            
        Returns:
        
"""
        # ``sec:discovery``: normalize the stage weights omega_i before
        # aggregating update features over model snapshots.
        if checkpoint_weights is None:
            checkpoint_weights = [1.0 / len(ckpts)] * len(ckpts)
        else:
            
            total_weight = sum(checkpoint_weights)
            checkpoint_weights = [w / total_weight for w in checkpoint_weights]
        
        
        ckpts_str = [str(ckpt) for ckpt in ckpts]
        
        
        if analyze_ckpts is None:
            analyze_ckpts = ["weight"]
        
        logger.info(f" starting gradient data ")
        logger.info(f" task count : {len(task_names)}")
        logger.info(f" checking : {ckpts_str}")
        logger.info(f" analyzing checking : {analyze_ckpts}")
        logger.info(f" task grouping : {bool(task_groups)}")
        
        
        gradients_dict = self._initialize_gradients_dict(task_names, analyze_ckpts, ckpts_str, load_selfins)
        
        
        for i, ckpt in enumerate(ckpts_str):
            self._process_checkpoint(
                gradients_dict, task_names, ckpt, checkpoint_weights[i],
                analyze_ckpts, task_groups, load_selfins
            )
        
        return gradients_dict
    
    def summary_statistics(self, gradients_dict: Dict) -> None:
        """Implementation helper."""
        logger.info("=== gradient data ===")
        
        if 'weighted' in gradients_dict:
            logger.info(" gradient :")
            for task_name, gradients in gradients_dict['weighted'].items():
                if isinstance(gradients, (list, np.ndarray)) and len(gradients) > 0:
                    logger.info(f" task {task_name}: {len(gradients)} sample ")
        
        if 'individual' in gradients_dict:
            logger.info(" checking gradient :")
            for ckpt, task_data in gradients_dict['individual'].items():
                logger.info(f" checking {ckpt}:")
                for task_name, gradients in task_data.items():
                    if isinstance(gradients, (list, np.ndarray)) and len(gradients) > 0:
                        logger.info(f" task {task_name}: {len(gradients)} sample ")
        
        if 'selfins' in gradients_dict:
            logger.info("Self-influence data :")
            for ckpt, task_data in gradients_dict['selfins'].items():
                logger.info(f" checking {ckpt}:")
                for task_name, selfins in task_data.items():
                    if isinstance(selfins, (list, np.ndarray)) and len(selfins) > 0:
                        logger.info(f" task {task_name}: {len(selfins)} sample ")
    
    def _initialize_gradients_dict(self, task_names: List[str], analyze_ckpts: List[str], 
                                  ckpts_str: List[str], load_selfins: bool) -> Dict:
        """Implementation helper."""
        gradients_dict = {'individual': {}}
        
        
        if "weight" in analyze_ckpts:
            gradients_dict['weighted'] = {task_name: [] for task_name in task_names}
            if load_selfins:
                gradients_dict['weighted_selfins'] = {task_name: [] for task_name in task_names}
                gradients_dict['selfins'] = {}
                
        
        for ckpt in analyze_ckpts:
            if ckpt != "weight" and ckpt in ckpts_str:
                gradients_dict['individual'][str(ckpt)] = {task_name: [] for task_name in task_names}
                if load_selfins:
                    if 'selfins' not in gradients_dict:
                        gradients_dict['selfins'] = {}
                    gradients_dict['selfins'][str(ckpt)] = {task_name: [] for task_name in task_names}
        
        return gradients_dict
    
    def _process_checkpoint(self, gradients_dict: Dict, task_names: List[str], 
                          ckpt: str, checkpoint_weight: float, analyze_ckpts: List[str],
                          task_groups: Optional[Dict[str, List[str]]], load_selfins: bool):
        """Implementation helper."""
        
        process_individual = ckpt in analyze_ckpts
        process_weighted = "weight" in analyze_ckpts
        
        if not (process_individual or process_weighted):
            return
            
        
        for task_name in task_names:
            
            gradients, selfins = self._load_task_gradients(
                task_name, ckpt, task_groups, load_selfins
            )
            
            if gradients is None:
                continue
                
            
            if process_weighted:
                self._update_weighted_gradients(
                    gradients_dict, task_name, gradients, selfins, 
                    checkpoint_weight, load_selfins
                )
            
            
            if process_individual:
                gradients_dict['individual'][str(ckpt)][task_name] = gradients.cpu().numpy()
                
                if load_selfins and selfins is not None:
                    gradients_dict['selfins'][str(ckpt)][task_name] = selfins.cpu().numpy()
    
    def _update_weighted_gradients(self, gradients_dict: Dict, task_name: str,
                                  gradients: torch.Tensor, selfins: Optional[torch.Tensor],
                                  weight: float, load_selfins: bool):
        """Accumulate the checkpoint-weighted trajectory for one target task.

        Paper reference: the task trajectory equation in ``sec:discovery``.
        """
        weighted_grad = gradients.cpu().numpy() * weight
        if len(gradients_dict['weighted'][task_name]) == 0:
            gradients_dict['weighted'][task_name] = weighted_grad
        else:
            gradients_dict['weighted'][task_name] += weighted_grad
        
        
        if load_selfins and selfins is not None:
            weighted_selfins = selfins.cpu().numpy() * weight
            if len(gradients_dict['weighted_selfins'][task_name]) == 0:
                gradients_dict['weighted_selfins'][task_name] = weighted_selfins
            else:
                gradients_dict['weighted_selfins'][task_name] += weighted_selfins

    def _load_task_gradients(self, task_name: str, ckpt: str, 
                            task_groups: Optional[Dict[str, List[str]]], 
                            load_selfins: bool) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Implementation helper."""
        device = torch.device("cpu")
        
        if task_groups and task_name in task_groups:
            return self._load_task_group_gradients(
                task_name, ckpt, task_groups, device, load_selfins
            )
        else:
            return self._load_single_task_gradients(
                task_name, ckpt, device, load_selfins
            )
    
    def _load_single_task_gradients(self, task_name: str, ckpt: str, 
                                   device: torch.device, load_selfins: bool) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Implementation helper."""
        validation_path = self.validation_path_template.format(task_name, ckpt)
        if self.base_dir:
            validation_path = os.path.join(self.base_dir, validation_path)
        
        logger.info("Loading gradients for task %s from %s", task_name, validation_path)
        
        if not os.path.exists(validation_path):
            logger.warning("Gradient path %s does not exist, skipping", validation_path)
            return None, None
            
        gradients = load_gradients(validation_path, device=device, normalize=self.normalize)
        
        
        selfins = None
        if load_selfins:
            try:
                selfins = merge_info(validation_path, prefix="selfins")
            except Exception as e:
                logger.warning("Failed to load self-influence scores for %s: %s", task_name, e)
        
        return gradients, selfins
    
    def _load_task_group_gradients(self, task_name: str, ckpt: str, 
                                  task_groups: Dict[str, List[str]], device: torch.device,
                                  load_selfins: bool) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Implementation helper."""
        subtasks = task_groups[task_name]
        all_gradients = []
        all_selfins = [] if load_selfins else None
        
        for subtask in subtasks:
            validation_path = self.validation_path_template.format(subtask, ckpt)
            if self.base_dir:
                validation_path = os.path.join(self.base_dir, validation_path)
            
            logger.info("Loading gradients for subtask %s from %s", subtask, validation_path)
            
            if not os.path.exists(validation_path):
                logger.warning("Gradient path %s does not exist, skipping subtask", validation_path)
                continue
                
            subtask_gradients = load_gradients(validation_path, device=device, normalize=self.normalize)
            all_gradients.append(subtask_gradients)
            
            
            if load_selfins:
                try:
                    subtask_selfins = merge_info(validation_path, prefix="selfins")
                    all_selfins.append(subtask_selfins)
                except Exception as e:
                    logger.warning("Failed to load self-influence scores for %s: %s", subtask, e)
        
        if not all_gradients:
            logger.warning("No valid gradients for task group %s at checkpoint %s", task_name, ckpt)
            return None, None
        
        gradients = torch.cat(all_gradients, dim=0)
        selfins = torch.cat(all_selfins, dim=0) if load_selfins and all_selfins else None
        
        return gradients, selfins

#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------

class GradientDataProcessor:
    """Implementation helper."""
    
    def __init__(self, 
                 sample_ratio: float = 1.0,
                 fixed_samples: Optional[int] = None,
                 balance_strategy: str = 'none',
                 standardize: bool = False):
        """Implementation helper."""
        self.sample_ratio = sample_ratio
        self.fixed_samples = fixed_samples
        self.balance_strategy = balance_strategy
        self.standardize = standardize
        
        logger.info(f" gradient data processing ")
        logger.info(f" sampling ratio : {sample_ratio}")
        logger.info(f" sampling : {fixed_samples}")
        logger.info(f"status{balance_strategy}")
        logger.info(f"status{standardize}")
        
    def sample_and_stack(self,
                        task_data_dict: Dict[str, np.ndarray],
                        sample_indices: Optional[Dict[str, np.ndarray]] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict[str, np.ndarray]]]:
        """Implementation helper."""
        
        valid_tasks = {task: grads for task, grads in task_data_dict.items() 
                      if isinstance(grads, (list, np.ndarray)) and len(grads) > 0}
        
        if not valid_tasks:
            logger.warning(" task data ")
            return None, None, None
        
        task_sizes = {task: len(grads) for task, grads in valid_tasks.items()}
        
        
        samples_per_task = self._determine_samples_per_task(task_sizes)
        
        combined_data = []
        task_labels = []
        indices_dict = {}
        data_ndim = None
        
        
        for task_name, gradients in valid_tasks.items():
            
            if samples_per_task is not None:
                num_samples = samples_per_task
            else:
                num_samples = max(1, int(len(gradients) * self.sample_ratio))
            
            logger.debug(" task %s: sample %s, sampling %s ", task_name, len(gradients), num_samples)
            
            
            indices = self._get_sampling_indices(task_name, gradients, num_samples, sample_indices)
            
            
            sampled_gradients = gradients[indices]
            indices_dict[task_name] = indices
            
            
            if data_ndim is None:
                data_ndim = sampled_gradients.ndim
            
            combined_data.append(sampled_gradients)
            task_labels.extend([task_name] * len(sampled_gradients))
        
        if not combined_data:
            return None, None, None
        
        
        if data_ndim == 1:
            combined_data = np.concatenate(combined_data)
        else:
            combined_data = np.vstack(combined_data)
        
        task_labels = np.array(task_labels)
        
        
        if self.standardize:
            combined_data = self._standardize_data(combined_data)
        
        logger.info(" dataset : %s, %s task ", combined_data.shape, len(np.unique(task_labels)))
        
        return combined_data, task_labels, indices_dict
    
    def process_gradients(self, gradients_dict: Dict, 
                         return_indices: bool = False,
                         external_sample_indices: Optional[Dict[str, np.ndarray]] = None) -> Dict:
        """Implementation helper."""
        result_dict = {}
        sample_indices = external_sample_indices  
        
        
        weighted_data, weighted_labels, new_indices = self._process_data_with_sampling(
            gradients_dict, 'weighted', sample_indices
        )
        
        
        if new_indices and sample_indices is None:
            sample_indices = new_indices
        
        
        if weighted_data is not None:
            if return_indices:
                result_dict['weighted'] = (weighted_data, weighted_labels, sample_indices)
            else:
                result_dict['weighted'] = (weighted_data, weighted_labels)
        
        
        if 'weighted_selfins' in gradients_dict:
            weighted_selfins_data, weighted_selfins_labels, _ = self._process_data_with_sampling(
                gradients_dict, 'weighted_selfins', sample_indices
            )
            
            if weighted_selfins_data is not None:
                if return_indices:
                    result_dict['weighted_selfins'] = (weighted_selfins_data, weighted_selfins_labels, sample_indices)
                else:
                    result_dict['weighted_selfins'] = (weighted_selfins_data, weighted_selfins_labels)
        
        
        if 'individual' in gradients_dict and gradients_dict['individual']:
            result_dict['individual'] = {}
            
            for ckpt, task_data in gradients_dict['individual'].items():
                logger.info(f"Processing checkpoint {ckpt} data...")
                
                ckpt_data, ckpt_labels, _ = self.sample_and_stack(
                    task_data, sample_indices=sample_indices
                )
                
                if ckpt_data is None:
                    logger.warning(f"No valid data for checkpoint {ckpt}, skipping...")
                    continue
                    
                logger.info(f"Checkpoint {ckpt} data shape: {ckpt_data.shape}")
                
                if return_indices:
                    result_dict['individual'][ckpt] = (ckpt_data, ckpt_labels, sample_indices)
                else:
                    result_dict['individual'][ckpt] = (ckpt_data, ckpt_labels)
        
        
        if 'selfins' in gradients_dict and gradients_dict['selfins']:
            result_dict['selfins'] = {}
            
            for ckpt, task_data in gradients_dict['selfins'].items():
                logger.info(f"Processing self-influence scores for checkpoint {ckpt}...")
                
                selfins_data, selfins_labels, _ = self.sample_and_stack(
                    task_data, sample_indices=sample_indices
                )
                
                if selfins_data is None:
                    logger.warning(f"No valid self-influence data for checkpoint {ckpt}, skipping...")
                    continue
                    
                logger.info(f"Checkpoint {ckpt} self-influence data shape: {selfins_data.shape}")
                
                if return_indices:
                    result_dict['selfins'][ckpt] = (selfins_data, selfins_labels, sample_indices)
                else:
                    result_dict['selfins'][ckpt] = (selfins_data, selfins_labels)
        
        return result_dict
    
    def get_analysis_data(self, processed_data: Dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """Implementation helper."""
        if not processed_data:
            logger.error(" processing data ")
            return None, None, None
        
        
        if 'weighted' in processed_data:
            logger.info(" using gradient analyzing ")
            data = processed_data['weighted']
            if len(data) == 3:  
                return data[0], data[1], data[2]
            else:
                return data[0], data[1], None
        
        
        elif 'individual' in processed_data and processed_data['individual']:
            first_ckpt = next(iter(processed_data['individual'].keys()))
            logger.info(f" using checking {first_ckpt} gradient analyzing ")
            data = processed_data['individual'][first_ckpt]
            if len(data) == 3:  
                return data[0], data[1], data[2]
            else:
                return data[0], data[1], None
        
        else:
            logger.error(" for analyzing gradient data ")
            return None, None, None
    
    def _determine_samples_per_task(self, task_sizes: Dict[str, int]) -> Optional[int]:
        """Implementation helper."""
        if self.balance_strategy == 'undersample':
            samples_per_task = min(task_sizes.values())
            logger.info(": sampling task %s", samples_per_task)
        elif self.balance_strategy == 'oversample':
            samples_per_task = max(task_sizes.values())
            logger.info(": sampling %s", samples_per_task)
        elif self.fixed_samples is not None:
            samples_per_task = self.fixed_samples
            logger.info(" using sample : task %s sample ", self.fixed_samples)
        else:
            samples_per_task = None
            logger.info(" using sampling ratio : %.2f", self.sample_ratio)
        
        return samples_per_task
    
    def _get_sampling_indices(self, task_name: str, gradients: np.ndarray, 
                             num_samples: int, sample_indices: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
        """Implementation helper."""
        indices = None
        if sample_indices and task_name in sample_indices:
            indices = sample_indices[task_name]
            if max(indices) >= len(gradients):
                logger.warning(" task %s index , generating sampling ", task_name)
                indices = None
                
        if indices is None:
            if num_samples < len(gradients):
                
                indices = np.random.choice(len(gradients), num_samples, replace=False)
                indices = np.sort(indices)  
            elif num_samples > len(gradients) and self.balance_strategy == 'oversample':
                
                indices = np.random.choice(len(gradients), num_samples, replace=True)
            else:
                
                indices = np.arange(len(gradients))
        
        return indices
    
    def _standardize_data(self, data: np.ndarray) -> np.ndarray:
        """Implementation helper."""
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        return scaler.fit_transform(data)
    
    def _process_data_with_sampling(self, data_dict, key, indices=None):
        """Implementation helper."""
        if not data_dict or key not in data_dict or not data_dict[key]:
            return None, None, None
            
        logger.info(f"Processing {key} data...")
        data, labels, new_indices = self.sample_and_stack(
            data_dict[key], sample_indices=indices
        )
        
        if data is None:
            logger.warning(f"No valid data in {key}")
            return None, None, None
            
        logger.info(f"{key} data shape: {data.shape}")
        return data, labels, new_indices

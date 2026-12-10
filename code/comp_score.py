"""
Influence Score Computation Script for Training Data Selection
This module calculates influence scores to evaluate the importance of individual training examples
for various target tasks. It processes gradient information from multiple checkpoints and computes
both self-influence scores and tracin-based influence scores between training examples and
validation examples of target tasks.
The script supports:
- Processing multiple training files and checkpoints
- Weighted aggregation of scores across checkpoints
- Saving influence scores as dataset objects
- Task grouping (e.g., treating all mme subtasks as one mme task)
- Computing average self-influence scores for each target task
These influence scores can be used for data selection, curriculum learning, or identifying
important/harmful training examples for specific downstream tasks.

Paper references:
- Main paper, "Capability Attribution" (LaTeX label ``sec:cap_attr``).
- Technical appendix, "Trajectory Alignment Objective"
  (``app:traj_influence``) and "Self-Influence" (``app:self``).
- Technical appendix, Algorithm ``alg:core_exp``, Phases 2 and 3.

Normalized update features turn the matrix product into optimizer-space cosine
alignment.  This module averages that alignment over a capability's target
examples and accumulates it over checkpoints with normalized stage weights.

Usage:
    python comp_score.py --train_file_names [FILES] --ckpts [CHECKPOINTS] --checkpoint_weights [WEIGHTS] 
                         --target_task_names [TASKS] --output_path [OUTPUT_DIR]
"""
import argparse
import logging
import os
import sys
import torch
import numpy as np
from datasets import Dataset, DatasetDict
from utils import (
    calculate_influence_score, merge_info,
    load_gradients, prepare_task_groups
)


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    """Implementation helper."""
    argparser = argparse.ArgumentParser(
        description='Script for selecting the data for training')
    
    
    argparser.add_argument('--gradient_path', type=str, default="{} ckpt{}",
                       help='The path to the gradient file')
    argparser.add_argument('--validation_gradient_path', type=str,
                       default="{} ckpt{}", help='The path to the validation gradient file')
    argparser.add_argument('--output_path', type=str, default="selected_data",
                       help='The path to the output')
    
    
    argparser.add_argument('--train_file_names', type=str, nargs='+',
                       help='The name of the training file')
    argparser.add_argument('--ckpts', type=int, nargs='+',
                       help="Checkpoint numbers.")
    argparser.add_argument('--checkpoint_weights', type=float, nargs='+',
                       help="checkpoint weights")
    
    
    argparser.add_argument('--target_task_names', type=str,
                       nargs='+', help="The name of the target tasks")
    
    
    argparser.add_argument('--group_tasks', action='store_true',
                       help='Whether to group tasks with common prefixes (e.g., all mme-* tasks)')
    argparser.add_argument('--task_groups_file', type=str, default="/path/to/datasets/MMT-Bench/MMT-Bench_VAL/VAL_category_mapping.json",
                       help='Path to a JSON file defining custom task groupings')
    
    args = argparser.parse_args()
    
    
    validate_args(args)
    
    return args

def validate_args(args):
    """Implementation helper."""
    
    if not args.train_file_names:
        raise ValueError("No training file names provided")
    
    if not args.ckpts:
        raise ValueError("No checkpoints provided")
    
    if not args.target_task_names:
        raise ValueError("No target task names provided")
        
    
    if len(args.ckpts) != len(args.checkpoint_weights):
        raise ValueError("The number of checkpoints and checkpoint weights must be the same")
    
    
    missing_paths = []
    
    
    for train_file_name in args.train_file_names:
        for ckpt in args.ckpts:
            gradient_path = args.gradient_path.format(train_file_name, ckpt)
            if not os.path.exists(gradient_path):
                missing_paths.append(f" training gradient path does not exist : {gradient_path}")
    
    
    for target_task in args.target_task_names:
        for ckpt in args.ckpts:
            validation_path = args.validation_gradient_path.format(target_task, ckpt)
            if not os.path.exists(validation_path):
                missing_paths.append(f" validation gradient path does not exist : {validation_path}")
    
    
    if missing_paths:
        error_msg = " path does not exist :\n" + "\n".join(missing_paths)
        raise FileNotFoundError(error_msg)
    
    
    if sum(args.checkpoint_weights) != 1:
        s = sum(args.checkpoint_weights)
        if s == 0:
            raise ValueError("Sum of checkpoint weights cannot be zero")
        args.checkpoint_weights = [i/s for i in args.checkpoint_weights]

def process_target_task(target_task_name, ckpt, validation_path_template, train_gradients, checkpoint_weight, device, grouped_tasks=None):
    """Compute one checkpoint's train-to-capability trajectory influence.

    Paper reference: ``sec:cap_attr`` and Appendix ``app:traj_influence``.
    The target examples in ``grouped_tasks`` represent capability ``c_k``.
    """
    validation_gradients_list = []
    for task in grouped_tasks:
        validation_path = validation_path_template.format(task, ckpt)
        try:
            task_gradients = load_gradients(validation_path, device=device)
            validation_gradients_list.append(task_gradients)
        except Exception as e:
            logger.warning("Could not load gradients for %s at checkpoint %s: %s", task, ckpt, e)
    
    if not validation_gradients_list:
        logger.error("Failed to load any gradients for task group %s", target_task_name)
        return None
    
    # ``sec:cap_attr``: pool target examples belonging to capability c_k.
    validation_gradients = torch.cat(validation_gradients_list, dim=0)
    
    try:
        with torch.no_grad():
            # ``app:traj_influence``: normalized feature dot products implement
            # the checkpoint-wise cosine alignment; mean(-1) is E_{z' in c_k}.
            trac_influence = calculate_influence_score(
                training_info=train_gradients, validation_info=validation_gradients)
            train_tracins = trac_influence.mean(-1)
        
        return {
            'task_name': target_task_name,
            'col_name': f'ckpt_{ckpt}-target_{target_task_name}',
            'tracins': train_tracins.cpu().numpy(),
            'weighted_key': f'{target_task_name}_weighted',
            'weighted_value': train_tracins.cpu().numpy() * checkpoint_weight
        }
    except Exception as e:
        logger.error("Error calculating influence scores for %s at checkpoint %s: %s", 
                    target_task_name, ckpt, e)
        return None

def process_target_tasks(target_task_groups, ckpt, validation_path_template, 
                        train_gradients, checkpoint_weight, device):
    """Implementation helper."""
    
    task_results = []
    for group_name, tasks in target_task_groups.items():
        result = process_target_task(
            group_name,
            ckpt,
            validation_path_template,
            train_gradients,
            checkpoint_weight,
            device,
            tasks
        )
        
        if result:
            task_results.append(result)
    
    return task_results

def process_single_checkpoint(gradient_path, ckpt, checkpoint_weight, validation_path_template,
                             target_task_groups, train_file_name, device):
    """Compute and weight both MONA signals at one training snapshot.

    Paper reference: Appendix ``app:traj_influence`` uses ``omega_i`` for
    trajectory alignment, while ``app:self`` uses the same stage weighting for
    the raw-gradient magnitude stream.
    """
    checkpoint_influence = {}
    
    try:
        
        with torch.no_grad():
            train_gradients = load_gradients(gradient_path, device=device)
            
            train_selfins = merge_info(gradient_path, prefix="selfins")
    except Exception as e:
        logger.error("Failed to load data for %s at checkpoint %s: %s", train_file_name, ckpt, e)
        return checkpoint_influence
    
    # Appendix ``app:self``: apply this snapshot's normalized stage weight.
    checkpoint_influence[f'ckpt_{ckpt}-selfins'] = train_selfins
    checkpoint_influence['selfins_weighted'] = train_selfins * checkpoint_weight
    
    
    task_results = process_target_tasks(
        target_task_groups, ckpt, validation_path_template,
        train_gradients, checkpoint_weight, device
    )
    
    
    for result in task_results:
        checkpoint_influence[result['col_name']] = result['tracins']
        checkpoint_influence[result['weighted_key']] = result['weighted_value']
    
    
    del train_gradients
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return checkpoint_influence

def process_single_training_file(train_file_name, ckpts, checkpoint_weights, gradient_path_template,
                                validation_path_template, target_task_groups):
    """Aggregate trajectory and self-influence streams across snapshots.

    Paper reference: Appendix ``app:traj_influence`` and ``app:self``; the
    ``*_weighted`` fields accumulate the sum over stages.
    """
    logger.info("Processing training file: %s", train_file_name)
    influence_data = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    for i, ckpt in enumerate(ckpts):
        logger.info("Processing checkpoint %s", ckpt)
        gradient_path = gradient_path_template.format(train_file_name, ckpt)
        
        
        checkpoint_influence = process_single_checkpoint(
            gradient_path, ckpt, checkpoint_weights[i], 
            validation_path_template, target_task_groups, 
            train_file_name, device
        )
        
        # Sum omega_i-weighted contributions as specified by the trajectory
        # and self-influence definitions in the technical appendix.
        for key, value in checkpoint_influence.items():
            if key.endswith('_weighted') and key in influence_data:
                influence_data[key] += value
            else:
                influence_data[key] = value
    
    
    return Dataset.from_dict(influence_data)

def calculate_influence_scores(args):
    """Implementation helper."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    
    
    _, target_task_groups = prepare_task_groups(
        args.target_task_names, 
        group_tasks_flag=args.group_tasks, 
        task_groups_file=args.task_groups_file
    )
    
    
    all_influence_datasets = DatasetDict()
    
    for train_file_name in args.train_file_names:
        influence_dataset = process_single_training_file(
            train_file_name, args.ckpts, args.checkpoint_weights,
            args.gradient_path, args.validation_gradient_path,
            target_task_groups
        )
        all_influence_datasets[train_file_name] = influence_dataset
    
    return all_influence_datasets

def calculate_task_selfins(args):
    """Aggregate the capability-level self-influence demand signal.

    Paper reference: main-paper ``sec:budget`` and Appendix ``app:self``.
    Target examples are averaged within each discovered capability and then
    accumulated over checkpoints using the normalized stage weights.
    """
    logger.info(" starting computing task self-influence ")
    
    
    _, target_task_groups = prepare_task_groups(
        args.target_task_names, 
        group_tasks_flag=args.group_tasks, 
        task_groups_file=args.task_groups_file
    )
    
    
    task_selfins_data = {}
    
    
    for group_name, tasks in target_task_groups.items():
        
        task_selfins_dict = {}
        weighted_selfins = 0
        
        
        for i, ckpt in enumerate(args.ckpts):
            checkpoint_weight = args.checkpoint_weights[i]
            
            group_selfins_list = []
            for task in tasks:
                validation_path = args.validation_gradient_path.format(task, ckpt)
                try:
                    
                    task_selfins = merge_info(validation_path, prefix="selfins")
                    if task_selfins is not None and len(task_selfins) > 0:
                        
                        if torch.is_tensor(task_selfins):
                            task_selfins = task_selfins.cpu().numpy()
                        group_selfins_list.append(task_selfins)
                    else:
                        logger.warning(f" task {task} checking {ckpt} selfins")
                except Exception as e:
                    logger.warning(f" unable to loading task {task} checking {ckpt} selfins: {e}")
            
            if group_selfins_list:
                # ``sec:budget``: average the per-example magnitude within c_k.
                all_selfins = np.concatenate(group_selfins_list)
                avg_selfins = float(np.mean(all_selfins))
                
                task_selfins_dict[f'ckpt_{ckpt}'] = avg_selfins
                weighted_selfins += avg_selfins * checkpoint_weight
                
                logger.info(f" task {group_name} checking {ckpt} selfins: {avg_selfins}")
            else:
                logger.warning(f" task {group_name} checking {ckpt} unable to computing selfins")
        
        
        task_selfins_data[group_name] = {
            'per_checkpoint': task_selfins_dict,
            'weighted': weighted_selfins
        }
    
    return task_selfins_data

def save_results(all_influence_datasets, output_path, task_selfins_data=None):
    """Implementation helper."""
    
    # output_dir = os.path.join(output_path, "all_influence_scores")
    # os.makedirs(output_path, exist_ok=True)
    # all_influence_datasets.save_to_disk(output_dir)
    # logger.info("All influence scores saved to %s", output_dir)
    
    
    for train_file_name, dataset in all_influence_datasets.items():
        individual_output_dir = os.path.join(output_path, f"{train_file_name}_influence")
        dataset.save_to_disk(individual_output_dir)
        logger.info("Individual influence scores for %s saved to %s", train_file_name, individual_output_dir)
    
    
    if task_selfins_data is not None:
        
        output_file = os.path.join(output_path, "task_selfins.pt")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        torch.save(task_selfins_data, output_file)
        logger.info(f" task self-influence saving : {output_file}")

def main():
    """Implementation helper."""
    try:
        args = parse_args()
        logger.info("Starting influence score calculation with arguments: %s", args)
        
        
        all_influence_datasets = calculate_influence_scores(args)
        
        
        task_selfins_data = calculate_task_selfins(args)
        
        
        save_results(all_influence_datasets, args.output_path, task_selfins_data)
        
        logger.info("Influence score calculation completed successfully")
    except Exception as e:
        logger.error("An error occurred: %s", e, exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

"""Utility functions for data processing, features, and influence scoring.

The method-specific influence primitive is linked to the paper at its
definition below; the remaining helpers are general infrastructure.
"""
import glob
import math
import os
import re
import random
from datetime import datetime
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.functional import normalize

import tokenizers
from packaging import version
IS_TOKENIZER_GREATER_THAN_0_14 = version.parse(tokenizers.__version__) >= version.parse('0.14')


def set_random_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_output_directory(target_dir):
    """Create output directory if it doesn't exist (safe for multi-process)."""
    os.makedirs(target_dir, exist_ok=True)
    print("Directory Created or Existed:", target_dir)


def get_device_map_for_distributed():
    """Implementation helper."""
    if dist.is_initialized():
        
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        device_map = {"": f"cuda:{local_rank}"}
        return device_map
    else:
        
        return "auto"



def generate_versioned_output_dir(base_output_dir, experiment_name=None):
    """
    
    Args:
        
    Returns:
        
    Example:
        >>> generate_versioned_output_dir("./output")
        "./output/v0-20250615-143022"
        
        >>> generate_versioned_output_dir("./output", "lora_r8")
        "./output/v0-lora_r8-20250615-143022"
    
"""
    
    def _find_existing_versions(base_dir):
        """Implementation helper."""
        if not os.path.exists(base_dir):
            return []
        
        
        pattern = os.path.join(base_dir, "v*-*")
        existing_dirs = glob.glob(pattern)
        
        versions = []
        for dir_path in existing_dirs:
            if not os.path.isdir(dir_path):
                continue
                
            dir_name = os.path.basename(dir_path)
            
            match = re.match(r'v(\d+)-', dir_name)
            if match:
                versions.append(int(match.group(1)))
        
        return sorted(versions)
    
    def _get_next_version(existing_versions):
        """Implementation helper."""
        if not existing_versions:
            return 0
        else:
            return max(existing_versions) + 1
    
    
    os.makedirs(base_output_dir, exist_ok=True)
    
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    
    existing_versions = _find_existing_versions(base_output_dir)
    
    
    next_version = _get_next_version(existing_versions)
    
    
    if experiment_name:
        dir_name = f"v{next_version}-{experiment_name}-{timestamp}"
    else:
        dir_name = f"v{next_version}-{timestamp}"
    
    full_path = os.path.join(base_output_dir, dir_name)
    
    print(f"📂 generating output directory : {full_path}")
    
    return full_path



def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks."""
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]

def get_chunk(lst, n, k):
    """Get the k-th chunk from a list split into n chunks."""
    chunks = split_list(lst, n)
    return chunks[k]

def get_original_index(item_idx, chunk_idx, num_chunks, total_size):
    """Implementation helper."""
    chunk_size = math.ceil(total_size / num_chunks)
    original_idx = chunk_size * chunk_idx + item_idx
    
    
    if original_idx >= total_size:
        return None  
    return original_idx

def get_chunks_ind(lst, chunk_size):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]



# from .load_model_data import IndexedWrapper, get_collate_fn
# def validate_data_only(data_args, model_args):

#     from tqdm import tqdm
#     import concurrent.futures
    

    

#     from transformers import AutoProcessor
#     processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)
    
#     # Load dataset
#     from datasets import load_dataset
#     train_ds = load_dataset(
#         'json',
#         data_files=data_args.train_file,
#         split='train'
#     )
    

#     max_validation_samples = getattr(data_args, 'max_validation_samples', 0)
#     if max_validation_samples > 0 and len(train_ds) > max_validation_samples:
#         total_samples = len(train_ds)
#         train_ds = train_ds.select(range(max_validation_samples))

    
#     train_ds = IndexedWrapper(train_ds)
    

#     image_token_id = processor.tokenizer.additional_special_tokens_ids[
#         processor.tokenizer.additional_special_tokens.index("<image>")]
    

#     stats = {
#         'total_samples': len(train_ds),
#         'successful_samples': 0,
#         'failed_samples': 0,
#         'error_samples': []
#     }
    
#     def process_single_sample(sample):

#         try:

#             collate_fn = get_collate_fn(processor, image_token_id)
#             batch = collate_fn([sample])
            

#             sample_indices = batch.get("__sample_indices__", [sample.get('__index__', 'unknown')])
#             sample_id = sample_indices[0]
            

#             required_keys = ['input_ids', 'attention_mask', 'labels']
#             missing_keys = [key for key in required_keys if key not in batch]
#             if missing_keys:
#                 raise ValueError(f"Missing keys: {missing_keys}")
            

#             input_shape = batch['input_ids'].shape
#             label_shape = batch['labels'].shape
            
#             if input_shape != label_shape:
#                 raise ValueError(f"Shape mismatch: input_ids {input_shape} vs labels {label_shape}")
            
#             return {
#                 'success': True,
#                 'sample_id': sample_id,
#                 'input_shape': input_shape,
#                 'sample_idx': sample.get('__index__', 'unknown')
#             }
            
#         except Exception as e:
#             return {
#                 'success': False,
#                 'sample_id': sample.get('__index__', 'unknown'),
#                 'error_type': type(e).__name__,
#                 'error_message': str(e),
#                 'sample_idx': sample.get('__index__', 'unknown')
#             }
    
#     def get_optimal_max_workers(batch_size, sample_complexity='medium'):

#         import os
#         import psutil
        
#         cpu_count = os.cpu_count() or 4
#         available_memory_gb = psutil.virtual_memory().available / (1024**3)
        
#         if sample_complexity == 'high':
#             base_workers = min(2, cpu_count // 2)
#         elif sample_complexity == 'low':
#             base_workers = min(8, cpu_count)
#         else:  # medium
#             base_workers = min(4, int(cpu_count // 1.5))
        
#         memory_limited_workers = int(available_memory_gb * 2)
#         batch_limited_workers = min(batch_size, 8)
        
#         optimal_workers = max(1, min(base_workers, memory_limited_workers, batch_limited_workers))
#         return int(optimal_workers)
    

#     batch_size = 16
#     total_batches = (len(train_ds) + batch_size - 1) // batch_size

    
#     if use_batch_processing:

        

#         batch_pbar = tqdm(
#             total=total_batches, 

#             unit="batch"
#         )
        

#         sample_pbar = tqdm(
#             total=len(train_ds),

#             unit="sample",
#             position=1
#         )
        
#         for batch_idx in range(total_batches):
#             start_idx = batch_idx * batch_size
#             end_idx = min(start_idx + batch_size, len(train_ds))
            

#             batch_samples = [train_ds[i] for i in range(start_idx, end_idx)]
            

#             max_workers = get_optimal_max_workers(len(batch_samples))
#             # max_workers = 32
            

#             with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:

#                 future_to_sample = {
#                     executor.submit(process_single_sample, sample): sample 
#                     for sample in batch_samples
#                 }
                

#                 for future in concurrent.futures.as_completed(future_to_sample):
#                     result = future.result()
                    
#                     if result['success']:
#                         stats['successful_samples'] += 1
#                     else:
#                         stats['failed_samples'] += 1
#                         error_info = {
#                             'sample_idx': result['sample_idx'],
#                             'sample_id': result['sample_id'],
#                             'error_type': result['error_type'],
#                             'error_message': result['error_message']
#                         }
#                         stats['error_samples'].append(error_info)
                        

#                         tqdm.write(f"❌ Sample {result['sample_id']}: {result['error_type']} - {result['error_message']}")
                    

#                     sample_pbar.update(1)
                    

#                     success_rate = stats['successful_samples'] / (stats['successful_samples'] + stats['failed_samples']) if (stats['successful_samples'] + stats['failed_samples']) > 0 else 0

            

#             batch_pbar.update(1)
#             current_success_rate = stats['successful_samples'] / (stats['successful_samples'] + stats['failed_samples']) if (stats['successful_samples'] + stats['failed_samples']) > 0 else 0

            

#             if stats['failed_samples'] >= 10 and stats['successful_samples'] == 0:

#                 break
        
#         batch_pbar.close()
#         sample_pbar.close()
        
#     else:

        

#         pbar = tqdm(
#             train_ds, 

#             unit="sample"
#         )
        
#         for sample in pbar:
#             result = process_single_sample(sample)
            
#             if result['success']:
#                 stats['successful_samples'] += 1
#             else:
#                 stats['failed_samples'] += 1
#                 error_info = {
#                     'sample_idx': result['sample_idx'],
#                     'sample_id': result['sample_id'],
#                     'error_type': result['error_type'],
#                     'error_message': result['error_message']
#                 }
#                 stats['error_samples'].append(error_info)
                

#                 tqdm.write(f"❌ Sample {result['sample_id']}: {result['error_type']} - {result['error_message']}")
            

#             success_rate = stats['successful_samples'] / (stats['successful_samples'] + stats['failed_samples']) if (stats['successful_samples'] + stats['failed_samples']) > 0 else 0

            

#             if stats['failed_samples'] >= 10 and stats['successful_samples'] == 0:

#                 break
        
#         pbar.close()
    

#     print("\n" + "="*60)

#     print("="*60)
    

#     total_processed = stats['successful_samples'] + stats['failed_samples']
#     success_rate = stats['successful_samples'] / total_processed if total_processed > 0 else 0
    






    

#     if stats['error_samples']:

#         error_types = {}
#         for error in stats['error_samples']:
#             error_type = error['error_type']
#             error_types[error_type] = error_types.get(error_type, 0) + 1
        
#         for error_type, count in sorted(error_types.items(), key=lambda x: x[1], reverse=True):
#             percentage = count / len(stats['error_samples']) * 100
#             print(f"   {error_type}: {count} ({percentage:.1f}%)")
        


#         for i, error in enumerate(stats['error_samples'][:5]):
#             print(f"   {i+1}. Sample {error['sample_id']}: {error['error_type']}")
#             print(f"      {error['error_message'][:100]}{'...' if len(error['error_message']) > 100 else ''}")
        
#         if len(stats['error_samples']) > 5:

        


#         common_errors = {}
#         for error in stats['error_samples']:
#             error_msg = error['error_message']
#             if 'list object has no element 0' in error_msg:
#                 common_errors['empty_messages'] = common_errors.get('empty_messages', 0) + 1
#             elif 'Missing keys' in error_msg:
#                 common_errors['missing_keys'] = common_errors.get('missing_keys', 0) + 1
#             elif 'Image' in error_msg:
#                 common_errors['image_errors'] = common_errors.get('image_errors', 0) + 1
        
#         if 'empty_messages' in common_errors:

#         if 'missing_keys' in common_errors:

#         if 'image_errors' in common_errors:

    
#     else:

    

#     from datetime import datetime
#     import json
    
#     report = {
#         'timestamp': datetime.now().isoformat(),
#         'data_file': data_args.train_file,
#         'model_path': model_args.model_name_or_path,
#         'validation_stats': stats,
#         'performance_info': {
#             'samples_validated': total_processed,
#             'validation_method': 'batch_parallel' if use_batch_processing else 'serial',
#             'success_rate': success_rate
#         }
#     }
    
#     report_file = f"data_validation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
#     with open(report_file, 'w', encoding='utf-8') as f:
#         json.dump(report, f, indent=2, ensure_ascii=False)
    

#     print("="*60)
    
#     return stats['failed_samples'] == 0


def calculate_influence_score(training_info: torch.Tensor, validation_info: torch.Tensor):
    """Calculate one-checkpoint train-to-target trajectory alignment.

    Paper reference: main-paper ``sec:cap_attr`` and Appendix
    ``app:traj_influence``.  ``load_gradients`` L2-normalizes both feature
    matrices, so this matrix product is the pairwise cosine term in
    ``Inf^Traj``.  ``comp_score.py`` averages over target examples and applies
    the normalized checkpoint weight.

    Args:
        training_info (torch.Tensor): training info (gradients/representations) stored in a tensor of shape N x N_DIM
        validation_info (torch.Tensor): validation info (gradients/representations) stored in a tensor of shape N_VALID x N_DIM
    """
    # N x N_VALID
    influence_scores = torch.matmul(
        training_info, validation_info.transpose(0, 1))
    return influence_scores

def merge_info(file_dir: str, prefix="grads", normalize_data=False, save_file=False):
    """ Merge and normalize the representations and gradients into a single file. """
    
    info = [file for file in os.listdir(file_dir) if file.startswith(prefix)]

    
    def get_file_index(filename):
        try:
            
            return int(filename.split(".")[0].split("_")[1])
        except (IndexError, ValueError):
            print(f"Warning: Cannot extract index from filename {filename}, defaulting to 0")
            return 0

    info.sort(key=get_file_index)
    merged_data = []

    for file in info:
        file_path = os.path.join(file_dir, file)
        data = torch.load(file_path)

        if not torch.is_tensor(data):
            if not torch.is_tensor(data[0]):
                if len(data) > 1:
                    
                    main_part = data[:-1]  
                    last_part = data[-1:]  
                    
                    
                    try:
                        main_tensor = torch.tensor(main_part).flatten()
                        
                        last_tensor = torch.tensor(last_part).flatten()
                        
                        data = torch.cat([main_tensor, last_tensor])
                    except ValueError:
                        
                        processed = []
                        for item in data:
                            processed.append(torch.tensor(item))
                        data = torch.cat([t.flatten() for t in processed])
                else:
                    
                    data = torch.tensor(data).flatten()
            else:
                data = torch.cat(data, dim=0)

        if normalize_data:
            data = normalize(data, dim=1)
        merged_data.append(data)

    merged_data = torch.cat(merged_data, dim=0)

    # Whether to save the original data or not
    if save_file:
        
        norm_tag = "_norm" if normalize_data else "_orig"
        merged_file_path = os.path.join(file_dir, f"{prefix}_all{norm_tag}.pt")
        torch.save(merged_data, merged_file_path)
        norm_status = "normalized" if normalize_data else "unnormalized"
        print(
            f"Saving the {norm_status} {prefix} (Shape: {merged_data.shape}) to {merged_file_path}.")

    return merged_data

def merge_and_normalize_info(file_dir: str, prefix="grads", save_file=False):
    """Implementation helper."""
    return merge_info(file_dir, prefix, normalize_data=True, save_file=save_file)



def setup_model_gradients(model, setup_grads=True):
    """Configure which parameters require gradients and validate configuration.
    
    Args:
        model: The model to configure
        setup_grads: If True, configure gradients for LoRA parameters
    
    Returns:
        Number of parameters requiring gradients
    """
    model.train()  
    
    model.requires_grad_(False)
    # for p in model.parameters():
    #     p.requires_grad = False
        
    
    
    
    
    # Set up which parameters require gradients
    if setup_grads:
        for n, p in model.named_parameters():
            
            # if 'lora' in n and 'self_attn' in n:
            
            if 'lora' in n:
            
            
            
            
            # if 'lora' in n or 'mm_projector' in n:
                p.requires_grad = True
    
    # # Ensure only correct parameters require gradients in PEFT models
    # if isinstance(model, PeftModel):
    #     names = [n for n, p in model.named_parameters() 
    #             if p.requires_grad and "lora" not in n]
    #     assert len(names) == 0, f"Non-LoRA parameters require gradients: {names}"
    
    # Count parameters requiring gradients
    num_params = len([p for p in model.parameters() if p.requires_grad])
    print(f"Total number of parameters that require gradients: {num_params}")
    return num_params

"""Compute the LLaVA per-example optimization features used by MONA.

Paper references:
    - Main paper, "Intrinsic Capability Discovery via Dynamics"
      (LaTeX label ``sec:discovery``).
    - Technical appendix, "Self-Influence" (``app:self``) and
      "AdamW update signal" (``app:adamw``).
    - Technical appendix, Algorithm ``alg:core_exp``, Phase 1.

This file is the LLaVA-specific data/model adapter for the same feature
extraction procedure implemented by ``utils.gradient_utils.GradCollector``.
"""
import atexit
from dataclasses import dataclass, field
import logging
import os
import json
import argparse
import tempfile
from typing import Optional
import warnings
import torch
from tqdm import tqdm
import random
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from peft import PeftModel

# from utils import (
#     setup_output_directory, set_random_seed, get_chunk, get_original_index, setup_model_gradients
# )
from utils import (
    ChunkDataset, setup_model_gradients, get_chunk,
    setup_projector, GradCollector, load_optimizer_state,
    setup_output_directory, set_random_seed, get_original_index
    )
from llava.model.builder import load_pretrained_model
from llava.train.train import LazySupervisedDataset, DataCollatorForSupervisedDataset
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM, LlavaConfig

class ChunkDataset:
    def __init__(self, data_args):
        self.data_args = data_args
        self.original_data_size = None
        self._temp_file_path = None

    def _write_chunk_to_tempfile(self, chunk_data):
        tmp = tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.json')
        json.dump(chunk_data, tmp, ensure_ascii=False, indent=2)
        tmp.flush()
        tmp.close()
        self._temp_file_path = tmp.name
        
        atexit.register(self._cleanup_tempfile)
        return tmp.name

    def _cleanup_tempfile(self):
        if self._temp_file_path and os.path.exists(self._temp_file_path):
            try:
                os.remove(self._temp_file_path)
                print(f" automatically file : {self._temp_file_path}")
            except Exception as e:
                print(f" file failed : {e}")

    def get_dataset(self, num_chunks=1, chunk_idx=0, tokenizer=None):
        data_args = self.data_args
        with open(data_args.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.original_data_size = len(data)

        chunk_data = get_chunk(data, num_chunks, chunk_idx)
        temp_json_path = self._write_chunk_to_tempfile(chunk_data)

        train_dataset = LazySupervisedDataset(tokenizer=tokenizer,
                                data_path=temp_json_path,
                                data_args=data_args)
        print(f"Loaded dataset with {len(train_dataset)} samples.")

        return train_dataset
    
    def get_train_dataloader(self, train_dataset, data_collator, batch_size, shuffle=False, drop_last=False,
                             num_workers=4, pin_memory=True, persistent_workers=False, prefetch_factor=10):
        dataloader_params = {
            'collate_fn': data_collator,
            'num_workers': num_workers,
            'pin_memory': pin_memory,
            'persistent_workers': persistent_workers,
            'prefetch_factor': prefetch_factor
        }
        batch_sampler_params = {
            'drop_last': drop_last,
            'shuffle': shuffle,
        }

        return DataLoader(
            train_dataset,
            batch_size=batch_size,
            **batch_sampler_params,
            **dataloader_params
        )

def load_pretrained_model_lora(model_path, model_base, model_name, load_8bit=False, load_4bit=False, 
                              device_map="auto", device="cuda", model_dtype=torch.bfloat16, **kwargs):
    """Load pretrained model with LoRA weights."""
    kwargs = {"device_map": device_map, **kwargs}

    if device != "cuda":
        kwargs['device_map'] = {"": device}

    kwargs['torch_dtype'] = model_dtype

    if 'llava' in model_name.lower():
        # Load LLaVA model
        if 'lora' in model_name.lower() and model_base is None:
            warnings.warn('There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument.')
        if 'lora' in model_name.lower() and model_base is not None:
            lora_cfg_pretrained = LlavaConfig.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            print('Loading LLaVA from base model...')
            model = LlavaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs)
            token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
            if model.lm_head.weight.shape[0] != token_num:
                model.lm_head.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))
                model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))

            print('Loading additional LLaVA weights...')
            if os.path.exists(os.path.join(model_path, 'non_lora_trainables.bin')):
                non_lora_trainables = torch.load(os.path.join(model_path, 'non_lora_trainables.bin'), map_location='cpu')
            else:
                # this is probably from HF Hub
                from huggingface_hub import hf_hub_download
                def load_from_hf(repo_id, filename, subfolder=None):
                    cache_file = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        subfolder=subfolder)
                    return torch.load(cache_file, map_location='cpu')
                non_lora_trainables = load_from_hf(model_path, 'non_lora_trainables.bin')
            non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
            if any(k.startswith('model.model.') for k in non_lora_trainables):
                non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
            model.load_state_dict(non_lora_trainables, strict=False)

            print('Loading LoRA weights...')
            model = PeftModel.from_pretrained(model, model_path)

    image_processor = None

    if 'llava' in model_name.lower():
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device=device, dtype=torch.float16)
        image_processor = vision_tower.image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len


@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: str = 'square'

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser("Compute gradient features", add_help=True)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to the model checkpoint, None for pretrain mode")
    parser.add_argument("--output_dir", type=str, default='output_chunks')
    parser.add_argument("--proj_dim", type=int, default=8192, help="Dimension for gradient projection")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for projecting")
    parser.add_argument("--grad_type", type=str, default="sgd", choices=["sgd", "signgd", "adam", "adamw"],
                        help="Type of gradient computation to use")
    parser.add_argument("--compute_selfin", action="store_true", default=True, 
                        help="Whether to compute self-influence scores")
    parser.add_argument("--error_strategy", type=str, default="placeholder", choices=["placeholder", "skip"],
                        help="Strategy for handling error samples: 'placeholder' adds zero placeholders, 'skip' ignores them")
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed for reproducibility")
    
    
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to the training data.")
    parser.add_argument("--lazy_preprocess", action="store_true", default=False,
                        help="Whether to use lazy preprocessing.")
    parser.add_argument("--is_multimodal", action="store_true", default=False,
                        help="Whether the dataset is multimodal.")
    parser.add_argument("--image_folder", type=str, default=None,
                        help="Path to the image folder.")
    parser.add_argument("--image_aspect_ratio", type=str, default="pad",
                        help="Aspect ratio for images (default: pad).")
    
    return parser.parse_args()


def main():
    """Run Algorithm ``alg:core_exp`` Phase 1 for one LLaVA data chunk."""
    args = parse_arguments()
    
    
    set_random_seed(args.seed)
    
    setup_output_directory(args.output_dir)

    # Load model and processor
    tokenizer, model, image_processor, _ = load_pretrained_model_lora(
        model_path=args.model_path,
        model_base="/path/to/models/llm/vicuna/vicuna-7b-v1.5/",
        model_name='llava_lora',
        model_dtype=torch.bfloat16
    )
    tokenizer.model_max_length = 2048

    # Load data
    data_args = DataArguments(
        data_path=args.data_path,
        lazy_preprocess=args.lazy_preprocess,   # True
        is_multimodal=args.is_multimodal,   # True
        image_folder=args.image_folder, # /path/to/datasets/TinyLLaVA_train/dataset/
        image_aspect_ratio=args.image_aspect_ratio # pad
    )
    data_args.mm_use_im_start_end = False
    data_args.image_processor = image_processor

    chunk = ChunkDataset(data_args)
    try:
        dataset = chunk.get_dataset(args.num_chunks, args.chunk_idx, tokenizer)
        data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
        single_item_dataloader = chunk.get_train_dataloader(dataset, data_collator, batch_size=1)
    finally:
        chunk._cleanup_tempfile()

    # Set up model gradients and get gradient dimension
    grad_dim = setup_model_gradients(model)

    # Paper reference: Appendix ``app:adamw``, Eq. ``eq:adamw_update``.
    # The fixed projection turns the LoRA update signal into \tilde{Psi}.
    device = model.device
    dtype = model.dtype
    projector = setup_projector(grad_dim, args.proj_dim, device, dtype)

    # Paper reference: Appendix ``app:adamw``.
    # Reuse the optimizer moments recorded on the actual training trajectory.
    optimizer_state = None
    if args.grad_type in ["adam", "adamw"]:
        optimizer_state = load_optimizer_state(args.model_path, args.grad_type, model, device, dtype)

    # Create gradient configuration object
    gradient_collector = GradCollector(
        model=model,
        projector=projector,
        grad_type=args.grad_type,
        optimizer_state=optimizer_state,
        error_strategy=args.error_strategy,
    )

    
    def record_error(sample_idx, error):
        """Implementation helper."""
        original_idx = get_original_index(sample_idx, args.chunk_idx, args.num_chunks, chunk.original_data_size)
        with open(f"{args.output_dir}/error_samples.txt", "a", encoding='utf-8') as f:
            f.write(f" sample index : {original_idx}, error : {type(error).__name__}, error : {str(error)}\n")

    gradient_collector.set_error_callback(record_error)

    # Process data in batches
    
    def safe_dataloader_iter(dataloader):
        """Implementation helper."""
        dataloader_iter = iter(dataloader)
        total = len(dataloader)
        
        for idx in range(total):
            try:
                item = next(dataloader_iter)
                yield idx, item, None  
            except Exception as e:
                yield idx, None, e  

    batch = []
    batch_indices = []
    with tqdm(total=len(single_item_dataloader), desc="Processing individual samples") as pbar:
        for item_idx, item, error in safe_dataloader_iter(single_item_dataloader):
            pbar.update(1)
            
            if error:
                
                if batch:
                    gradient_collector(batch, batch_indices)

                    batch = []
                    batch_indices = []

                
                record_error(item_idx, error)
                                
                
                if args.error_strategy == "placeholder":
                    
                    gradient_collector.add_zero_placeholder()
                
                continue

            
            item_on_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in item.items()}
            item_on_device['images'] = item_on_device['images'].to(device, dtype=torch.bfloat16)
            batch.append(item_on_device)
            batch_indices.append(item_idx)

            
            if len(batch) == args.batch_size or item_idx == len(single_item_dataloader) - 1:
                gradient_collector(batch, batch_indices)
                batch = []
                batch_indices = []

    all_grads, all_norms = gradient_collector.get_grads()
    
    # ``grads`` supplies the trajectory features used in ``sec:discovery`` and
    # ``sec:cap_attr``; ``selfins`` supplies the stage signal from ``app:self``.
    torch.save(all_grads, f"{args.output_dir}/grads_{args.chunk_idx}.pt")
    if args.compute_selfin:
        torch.save(all_norms, f"{args.output_dir}/selfins_{args.chunk_idx}.pt")

if __name__ == '__main__':
    main()

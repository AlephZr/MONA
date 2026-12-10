"""Compute the per-example optimization features used by MONA.

Paper references:
    - Main paper, "Intrinsic Capability Discovery via Dynamics"
      (LaTeX label ``sec:discovery``).
    - Technical appendix, "Self-Influence" (``app:self``) and
      "AdamW update signal" (``app:adamw``).
    - Technical appendix, Algorithm ``alg:core_exp``, Phase 1.

This SmolVLM entry point evaluates one example at a time, records its raw
gradient norm for the released self-influence stream, applies the configured
optimizer-space transformation, and projects the resulting vector.  The
model-independent implementation of those steps is in
``utils.gradient_utils.GradCollector``.
"""
import os
import json
import argparse
import torch
from tqdm import tqdm

from utils import (
    ChunkDataset, setup_model_gradients, load_peft_model_and_processor,
    get_collate_fn,
    setup_projector, GradCollector, load_optimizer_state,
    setup_output_directory, set_random_seed, get_original_index
    )


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser("Compute gradient features", add_help=True)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--input_file", type=str)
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
    
    return parser.parse_args()


def main():
    """Run Algorithm ``alg:core_exp`` Phase 1 for one input-data chunk."""
    args = parse_arguments()
    
    
    set_random_seed(args.seed)
    
    setup_output_directory(args.output_dir)

    # Load model and processor
    model, processor = load_peft_model_and_processor(
        checkpoint_path=args.model_path,
    )

    # Load data
    chunk = ChunkDataset(args, args.input_file, processor)
    dataset = chunk.get_dataset(args.num_chunks, args.chunk_idx)
    image_token_id = processor.tokenizer.additional_special_tokens_ids[
        processor.tokenizer.additional_special_tokens.index("<image>")]
    data_collator = get_collate_fn(processor=processor, image_token_id=image_token_id)
    single_item_dataloader = chunk.get_train_dataloader(dataset, data_collator, batch_size=1)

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
            batch.append(item_on_device)
            batch_indices.append(item_idx)

            
            # # smolvlm_2.2b:5120
            # max_length = 5120
            # for item in batch:
            #     item['input_ids'] = item['input_ids'][:, :max_length]
            #     item['labels'] = item['labels'][:, :max_length]
            #     item['attention_mask'] = item['attention_mask'][:, :max_length]

            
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

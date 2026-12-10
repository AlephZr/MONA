from dataclasses import dataclass, field
import os
import sys
from typing import Optional
from datasets import load_dataset
from transformers import (
    HfArgumentParser, 
    TrainingArguments,
)


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import (
    load_model_processor, get_collate_fn, IndexedWrapper, RobustTrainer, 
    generate_versioned_output_dir
    )
from utils.save_optimizer import NamedOptimizerCallback


@dataclass
class ModelArguments:
    """Implementation helper."""
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )

@dataclass
class DataArguments:
    """Implementation helper."""
    train_file: Optional[str] = field(
        default=None,
        metadata={"help": "The input training data file (a jsonlines file)."}
    )
    validation_file: Optional[str] = field(
        default=None,
        metadata={"help": "An optional input evaluation data file (a jsonlines file)."}
    )

@dataclass
class SmolVLMTrainingArguments(TrainingArguments):
    """Implementation helper."""
    
    
    num_train_epochs: int = field(default=1, metadata={"help": "Number of training epochs"})
    per_device_train_batch_size: int = field(default=4, metadata={"help": "Batch size per device during training"})
    gradient_accumulation_steps: int = field(default=4, metadata={"help": "Number of updates steps to accumulate"})
    warmup_steps: int = field(default=50, metadata={"help": "Number of steps for the warmup in the lr scheduler"})
    learning_rate: float = field(default=1e-4, metadata={"help": "The initial learning rate"})
    weight_decay: float = field(default=0.01, metadata={"help": "Weight decay to apply"})
    
    
    logging_steps: int = field(default=25, metadata={"help": "Log every X updates steps"})
    save_strategy: str = field(default="steps", metadata={"help": "The checkpoint save strategy to use"})
    save_steps: int = field(default=250, metadata={"help": "Save checkpoint every X updates steps"})
    save_total_limit: int = field(default=1, metadata={"help": "Limit the total amount of checkpoints"})
    
    
    optim: str = field(default="adamw_torch", metadata={"help": "for 8-bit, paged_adamw_8bit, else adamw_hf"})
    bf16: bool = field(default=True, metadata={"help": "Whether to use bf16 precision"})
    
    
    report_to: str = field(default="tensorboard", metadata={"help": "The list of integrations to report to"})
    remove_unused_columns: bool = field(default=False, metadata={"help": "Remove columns not required by the model"})
    gradient_checkpointing: bool = field(default=True, metadata={"help": "Use gradient checkpointing to save memory"})

    
    preserve_data_order: bool = field(
        default=False, 
        metadata={"help": "Whether to preserve the original data order (disable shuffling)"}
    )

    def __post_init__(self):
        if self.output_dir is not None:
            
            self.output_dir = generate_versioned_output_dir(self.output_dir)
        
        super().__post_init__()

def main():
    # load argument
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, SmolVLMTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Load model and processor
    model, processor = load_model_processor(
        model_name_or_path=model_args.model_name_or_path,
    )

    
    # success = validate_data_only(data_args, model_args)
    # if success:
    
    # else:
    
    #     return

    # Load dataset
    train_ds = load_dataset(
        'json',  
        data_files=data_args.train_file,  
        split='train'
    )
    train_ds = IndexedWrapper(train_ds)

    image_token_id = processor.tokenizer.additional_special_tokens_ids[
        processor.tokenizer.additional_special_tokens.index("<image>")]
    collate_fn = get_collate_fn(processor=processor, image_token_id=image_token_id)

    # create callbacks list
    callbacks = [
        NamedOptimizerCallback(),  
    ]

    # Train
    trainer = RobustTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collate_fn,  
        callbacks=callbacks,  
    )

    trainer.train()


if __name__ == '__main__':
    main()

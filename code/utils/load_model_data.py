"""
Module for loading and setting up models for gradient computation.
"""
import os
import logging
from typing import Any, Union
from datetime import datetime
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
import json
import torch
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model, AutoPeftModelForCausalLM
try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Idefics3ForConditionalGeneration, Trainer
except:
    from transformers import AutoProcessor, BitsAndBytesConfig, Trainer
from datasets import Dataset

from .utils import get_chunk, get_device_map_for_distributed


# ===================For train========================
def load_model_processor(model_name_or_path, USE_LORA=True, USE_QLORA=False):
    device_map = get_device_map_for_distributed()

    processor = AutoProcessor.from_pretrained(
        model_name_or_path
    )

    if USE_QLORA or USE_LORA:
        lora_config = LoraConfig(
            r=8,
            lora_alpha=8,
            lora_dropout=0.1,
            target_modules=['down_proj','o_proj','k_proj','q_proj','gate_proj','up_proj','v_proj'],
            use_dora=False if USE_QLORA else True,
            init_lora_weights="gaussian"
        )
        lora_config.inference_mode = False
        if USE_QLORA:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )

        model = Idefics3ForConditionalGeneration.from_pretrained(
            model_name_or_path,
            quantization_config=bnb_config if USE_QLORA else None,
            _attn_implementation="flash_attention_2",
            device_map=device_map
        )
        model.add_adapter(lora_config)
        model.enable_adapters()
        if USE_QLORA:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)
        print(model.get_nb_trainable_parameters())
    else:
        model = Idefics3ForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            _attn_implementation="flash_attention_2",
        )

        # if you'd like to only fine-tune LLM
        for param in model.model.vision_model.parameters():
            param.requires_grad = False

    return model, processor


def get_collate_fn(processor, image_token_id):
    """Implementation helper."""
    
    def collate_fn(examples):
        """Implementation helper."""
        try:
            
            processed_samples = [
                _process_single_example(example, idx) 
                for idx, example in enumerate(examples)
            ]
            
            
            text_only_samples, multimodal_samples = _separate_samples_by_modality(processed_samples)
            
            
            batch_results = {}
            if text_only_samples:
                _process_text_only_batch(text_only_samples, batch_results)
            if multimodal_samples:
                _process_multimodal_batch(multimodal_samples, batch_results)
            
            
            return _reassemble_batch(batch_results, len(examples))
            
        except Exception as e:
            _log_batch_error(e, examples)
            raise
    
    def _process_single_example(example, idx):
        """Implementation helper."""
        sample_idx = example.get('__index__', f'batch_item_{idx}')
        
        
        try:
            
            example_images = example.get("images", [])
            processed_images = _load_images(example_images) if example_images else []
            has_images = len(processed_images) > 0
            
            
            processed_messages = _process_messages(example["messages"])
            
            
            text = processor.apply_chat_template(processed_messages, add_generation_prompt=False)
            
            return {
                'sample_idx': sample_idx,
                'original_index': idx,
                'text': text.strip(),
                'images': processed_images,
                'has_images': has_images
            }
            
        except Exception as e:
            print(f"❌ Sample {sample_idx} processing error: {e}")
            raise ValueError(f"Sample {sample_idx}: {str(e)}")
    
    def _load_images(image_list):
        """Implementation helper."""
        processed_images = []
        for image in image_list:
            if isinstance(image, str):
                image = Image.open(image).convert('RGB')
            processed_images.append(image)
        return processed_images
    
    def _process_messages(messages):
        """Implementation helper."""
        processed_messages = []
        
        for message in messages:
            role = message["role"]
            content = message["content"]
            processed_content = _process_message_content(content)
            
            processed_messages.append({
                "role": role,
                "content": processed_content
            })
        
        return processed_messages
    
    def _process_message_content(content):
        """Implementation helper."""
        processed_content = []
        
        if "<image>" in content:
            
            parts = content.split("<image>\n")
            for i, part in enumerate(parts):
                if i > 0:
                    processed_content.append({"type": "image"})
                if part.strip():
                    processed_content.append({
                        "type": "text", 
                        "text": part.strip()
                    })
        else:
            
            processed_content.append({
                "type": "text",
                "text": content.strip()
            })
        
        return processed_content
    
    def _separate_samples_by_modality(processed_samples):
        """Implementation helper."""
        text_only_samples = []
        multimodal_samples = []
        
        for sample in processed_samples:
            if sample['has_images']:
                multimodal_samples.append(sample)
            else:
                text_only_samples.append(sample)
        
        return text_only_samples, multimodal_samples
    
    def _process_text_only_batch(text_only_samples, batch_results):
        """Implementation helper."""
        texts = [sample['text'] for sample in text_only_samples]
        
        batch = processor(
            text=texts,
            images=None,
            return_tensors="pt",
            padding=True
        )
        
        
        for i, sample in enumerate(text_only_samples):
            batch_results[sample['original_index']] = {
                'input_ids': batch['input_ids'][i],
                'attention_mask': batch['attention_mask'][i],
                'pixel_values': None
            }
    
    def _process_multimodal_batch(multimodal_samples, batch_results):
        """Implementation helper."""
        texts = [sample['text'] for sample in multimodal_samples]
        images = [sample['images'] for sample in multimodal_samples]
        
        batch = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True
        )
        
        
        for i, sample in enumerate(multimodal_samples):
            batch_results[sample['original_index']] = {
                'input_ids': batch['input_ids'][i],
                'attention_mask': batch['attention_mask'][i],
                'pixel_values': batch.get('pixel_values', [None])[i] if 'pixel_values' in batch else None
            }
    
    def _reassemble_batch(batch_results, num_examples):
        """Implementation helper."""
        
        final_input_ids = []
        final_attention_mask = []
        final_pixel_values = []
        sample_indices = []
        
        for idx in range(num_examples):
            result = batch_results[idx]
            final_input_ids.append(result['input_ids'])
            final_attention_mask.append(result['attention_mask'])
            final_pixel_values.append(result['pixel_values'])
            sample_indices.append(idx)
        
        
        padded_inputs = _pad_sequences(final_input_ids, final_attention_mask)
        
        
        batch = {
            'input_ids': padded_inputs['input_ids'],
            'attention_mask': padded_inputs['attention_mask'],
            '__sample_indices__': sample_indices
        }
        
        
        pixel_values_tensor = _handle_pixel_values(final_pixel_values)
        if pixel_values_tensor is not None:
            batch['pixel_values'] = pixel_values_tensor
        
        
        batch['labels'] = _create_labels(batch['input_ids'])
        
        return batch
    
    def _pad_sequences(input_ids_list, attention_mask_list):
        """Implementation helper."""        
        pad_token_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        
        
        padded_input_ids = pad_sequence(
            input_ids_list, 
            batch_first=True, 
            padding_value=pad_token_id
        )
        
        padded_attention_mask = pad_sequence(
            attention_mask_list,
            batch_first=True,
            padding_value=0
        )
        
        return {
            'input_ids': padded_input_ids,
            'attention_mask': padded_attention_mask
        }
    
    def _handle_pixel_values(pixel_values_list):
        """Implementation helper."""
        has_pixel_values = any(pv is not None for pv in pixel_values_list)
        if not has_pixel_values:
            return None
        
        
        valid_pixel_values = [pv for pv in pixel_values_list if pv is not None]
        if not valid_pixel_values:
            return None
        
        
        if all(pv is not None for pv in pixel_values_list):
            return torch.stack(pixel_values_list)
        
        
        reference_shape = valid_pixel_values[0].shape
        processed_pixel_values = []
        
        for pv in pixel_values_list:
            if pv is not None:
                processed_pixel_values.append(pv)
            else:
                zero_tensor = torch.zeros(reference_shape, dtype=valid_pixel_values[0].dtype)
                processed_pixel_values.append(zero_tensor)
        
        return torch.stack(processed_pixel_values)
    
    def _create_labels(input_ids):
        """Implementation helper."""
        labels = input_ids.clone()
        pad_token_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        labels[labels == pad_token_id] = -100
        labels[labels == image_token_id] = -100
        return labels
    
    def _log_batch_error(error, examples):
        """Implementation helper."""
        print(f"❌ processing failed : {str(error)}")
        print(f"status{len(examples)}")
        for i, example in enumerate(examples[:3]):
            sample_idx = example.get('__index__', f'batch_item_{i}')
            has_images = bool(example.get("images", []))
            print(f" sample {sample_idx}status{has_images}")
    
    return collate_fn

class IndexedWrapper:
    """Implementation helper."""
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        item['__index__'] = idx  
        return item

class RobustTrainer(Trainer):
    """Implementation helper."""
    
    def __init__(self, *args, skip_error_batches=True, max_error_rate=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.skip_error_batches = skip_error_batches
        self.max_error_rate = max_error_rate
        
        
        self.batch_errors = 0
        self.total_batches = 0
        self.consecutive_errors = 0
        self.max_consecutive_errors = 10

        
        self.error_details = []

        
        log_dir = self.args.output_dir
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, "trainer_errors.log")
        
        
        self.error_logger = logging.getLogger("RobustTrainer")
        
        
        if not self.error_logger.handlers:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.error_logger.addHandler(handler)
            self.error_logger.setLevel(logging.WARNING)

    def get_train_dataloader(self):
        """Implementation helper."""
        
        preserve_order = getattr(self.args, 'preserve_data_order', False)
        
        if preserve_order:
            return self._get_ordered_train_dataloader()
        else:
            return super().get_train_dataloader()
    
    def _get_ordered_train_dataloader(self):
        """Implementation helper."""
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
                
        print("🔄 using ordered data loader ( disable data shuffling )")
        
        return DataLoader(
            self.train_dataset,
            batch_size=self._train_batch_size,
            sampler=None,  
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            shuffle=False,  
        )
    
    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch=None
    ) -> torch.Tensor:
        """Implementation helper."""
        self.total_batches += 1
        
        try:
            
            loss = super().training_step(model, inputs, num_items_in_batch)
            self.consecutive_errors = 0  
            return loss
            
        except RuntimeError as e:
            return self._handle_training_error(e, model, inputs)
        except ValueError as e:
            return self._handle_training_error(e, model, inputs)
        except Exception as e:
            return self._handle_training_error(e, model, inputs)
    
    def _handle_training_error(self, error, model, inputs):
        """Implementation helper."""
        self.batch_errors += 1
        self.consecutive_errors += 1
        
        error_msg = str(error)
        error_type = type(error).__name__
        
        
        error_detail = {
            'timestamp': datetime.now().isoformat(),
            'step': self.state.global_step,
            'epoch': self.state.epoch,
            'error_type': error_type,
            'error_message': error_msg,
            'batch_size': inputs.get('input_ids', torch.tensor([])).shape[0] if 'input_ids' in inputs else 0,
            'sequence_length': inputs.get('input_ids', torch.tensor([])).shape[1] if 'input_ids' in inputs else 0,
            
            'sample_info': self._extract_sample_info(inputs)
        }
        self.error_details.append(error_detail)
        
        
        self.error_logger.warning(
            f" training failed - Step {self.state.global_step}: {error_type} - {error_msg}"
        )

        
        if error_detail['sample_info']:
            self.error_logger.info(f" error : {error_detail['sample_info']}")
        
        
        if self._should_stop_training():
            self._save_error_report()  
            raise RuntimeError(" error error , training ")
        
        if self.skip_error_batches:
            
            print(f"⚠️ error (Step {self.state.global_step}): {error_type}")
            return torch.tensor(0.0, requires_grad=True, device=model.device)
        else:
            
            raise error
        
    def _extract_sample_info(self, inputs):
        """Implementation helper."""
        info = {}
        
        
        for key, value in inputs.items():
            if hasattr(value, 'shape'):
                info[f'{key}_shape'] = list(value.shape)
        
        
        if '__sample_indices__' in inputs:
            info['sample_indices'] = inputs['__sample_indices__']
        
        
        if 'input_ids' in inputs and inputs['input_ids'].numel() > 0:
            
            first_tokens = inputs['input_ids'][0][:20].tolist() if inputs['input_ids'].shape[0] > 0 else []
            info['first_20_tokens'] = first_tokens
        
        return info
    
    def _save_error_report(self):
        """Implementation helper."""
        if not self.error_details:
            return
        
        report_file = os.path.join(
            self.args.output_dir, 
            f"error_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        report = {
            'summary': {
                'total_steps': self.state.global_step,
                'total_batches': self.total_batches,
                'error_count': len(self.error_details),
                'error_rate': len(self.error_details) / max(self.total_batches, 1),
                'error_types': {}
            },
            'training_info': {
                'current_epoch': self.state.epoch,
                'model_name': getattr(self.model, 'name_or_path', 'unknown'),
                'batch_size': self.args.per_device_train_batch_size,
            },
            'error_details': self.error_details
        }
        
        
        for error in self.error_details:
            error_type = error.get('error_type', 'Unknown')
            report['summary']['error_types'][error_type] = \
                report['summary']['error_types'].get(error_type, 0) + 1
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📄 error saving : {report_file}")
        return report_file
    
    def _should_stop_training(self):
        """Implementation helper."""
        if self.total_batches == 0:
            return False
            
        
        error_rate = self.batch_errors / self.total_batches
        if error_rate > self.max_error_rate:
            self.error_logger.error(f" error : {error_rate:.2%} > {self.max_error_rate:.2%}")
            return True
        
        
        if self.consecutive_errors >= self.max_consecutive_errors:
            self.error_logger.error(f" error : {self.consecutive_errors}")
            return True
        
        return False
    
    def _inner_training_loop(
        self,
        batch_size=None,
        args=None,
        resume_from_checkpoint=None,
        trial=None,
        ignore_keys_for_eval=None
    ):
        """Implementation helper."""
        try:
            result = super()._inner_training_loop(
                batch_size, args, resume_from_checkpoint, trial, ignore_keys_for_eval
            )
            self._print_error_summary()
            return result
        except Exception as e:
            self._print_error_summary()
            raise
    
    def _print_error_summary(self):
        """Implementation helper."""
        if self.total_batches > 0:
            error_rate = self.batch_errors / self.total_batches
            print(f"\n📊 training error :")
            print(f"status{self.total_batches}")
            print(f" error : {self.batch_errors}")
            print(f" error : {error_rate:.2%}")
            print(f" succeeded : {(1-error_rate):.2%}")


# ===================For collect_grad========================
def load_peft_model_and_processor(checkpoint_path):
    """Implementation helper."""
    
    
    model = AutoPeftModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    
    base_model_path = model.peft_config[list(model.peft_config.keys())[0]].base_model_name_or_path
    
    
    processor = AutoProcessor.from_pretrained(base_model_path)
    
    return model, processor

class ChunkDataset:
    def __init__(self, args, input_file, processor):
        self.args = args
        self.train_dataset = input_file
        self.processor = processor
        self.original_data_size = None

    def _load_dataset_from_list(self, data_list):
        return Dataset.from_list(data_list)

    def get_dataset(self, num_chunks=1, chunk_idx=0):
        args = self.args
        dataset = self.train_dataset
        with open(dataset, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f if line.strip()]
        self.original_data_size = len(data)

        chunk_data = get_chunk(data, num_chunks, chunk_idx)

        train_dataset = self._load_dataset_from_list(chunk_data)
        logging.info(f"Loaded dataset {train_dataset} with {len(train_dataset)} samples.")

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

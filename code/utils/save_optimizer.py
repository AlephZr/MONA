import os
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

# from swift.plugin import extra_callbacks as plugin_extra_callbacks
# from swift.utils import get_logger

# logger = get_logger()

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NamedOptimizerCallback(TrainerCallback):
    """Implementation helper."""

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """Implementation helper."""
        
        if args.local_rank <= 0:
            
            output_dir = args.output_dir
            if state.best_model_checkpoint is not None and args.save_total_limit == 1:
                
                output_dir = state.best_model_checkpoint
            elif state.global_step > 0:
                
                output_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
                
            
            os.makedirs(output_dir, exist_ok=True)
            
            
            self.save_optimizer_with_named_keys(kwargs.get('optimizer'), kwargs.get('model'), output_dir)
            logger.info(f" saving parameter {output_dir}")
            
        return control
            
    def save_optimizer_with_named_keys(self, optimizer, model, output_dir):
        """Implementation helper."""
        
        param_to_name = {}
        ptr_to_name = {}
        is_ddp = isinstance(model, DDP)
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                if is_ddp and name.startswith("module."):
                    name = name[7:]  
                param_to_name[param] = name
                ptr_to_name[param.data_ptr()] = name
                
        logger.info(f" training parameter total : {len(param_to_name)}")
        
        
        state_dict = optimizer.state_dict()
        
        
        ordered_params = []
        for group in optimizer.param_groups:
            ordered_params.extend(group['params'])
            
        
        new_state = {}
        param_id_to_name = {}
        
        
        for param_id, state in state_dict['state'].items():
            param_name = None
            
            
            if isinstance(param_id, int) and param_id < len(ordered_params):
                
                param = ordered_params[param_id]
                ptr = param.data_ptr()
                param_name = param_to_name.get(param) or ptr_to_name.get(ptr)
                if param_name:
                    param_id_to_name[param_id] = param_name
                    
            elif hasattr(param_id, 'data_ptr'):
                
                ptr = param_id.data_ptr()
                param_name = param_to_name.get(param_id) or ptr_to_name.get(ptr)
                if param_name:
                    param_id_to_name[ptr] = param_name
                    
            
            if param_name:
                new_state[param_name] = state
                
        assert len(new_state) == len(param_to_name), f" parameter count : {len(new_state)} vs {len(param_to_name)}"
        
        
        new_state_dict = state_dict.copy()
        new_state_dict['state'] = new_state
        
        
        new_state_dict['param_id_to_name'] = param_id_to_name
        
        
        file_path = os.path.join(output_dir, 'named_optimizer.pt')
        torch.save(new_state_dict, file_path)


# plugin_extra_callbacks.append(NamedOptimizerCallback)

"""Gradient and optimizer-space feature utilities for MONA.

Paper references:
    - Main paper: capability discovery and attribution (``sec:discovery`` and
      ``sec:cap_attr``).
    - Technical appendix: self-influence (``app:self``), AdamW update signal
      (``app:adamw``), and trajectory alignment (``app:traj_influence``).
    - Technical appendix: Algorithm ``alg:core_exp``, Phases 1 and 2.
"""
import os
import warnings
from abc import ABC, abstractmethod
import torch
from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype, _has_foreach_support
from torch.nn.functional import normalize
from trak.projectors import CudaProjector, ProjectionType



class GradientProcessorStrategy(ABC):
    """Base strategy class for gradient processing.
    
    This abstract class defines the interface for all gradient processing strategies.
    Each concrete strategy implements a specific way to process gradients.
    """
    def __init__(self, target_device=None):
        self.target_device = target_device or self._get_default_device()
    
    def _get_default_device(self):
        """Implementation helper."""
        if torch.cuda.is_available():
            return f'cuda:{torch.cuda.current_device()}'
        return 'cpu'
    
    def _ensure_same_device(self, tensors):
        """Implementation helper."""
        def move_to_device(tensor):
            if tensor is None:
                return None
            if isinstance(tensor, torch.Tensor):
                return tensor.to(self.target_device)
            return tensor
        
        if isinstance(tensors, list):
            return [move_to_device(tensor) for tensor in tensors]
        elif isinstance(tensors, tuple):
            return tuple(move_to_device(tensor) for tensor in tensors)
        elif isinstance(tensors, dict):
            return {key: move_to_device(tensor) for key, tensor in tensors.items()}
        elif isinstance(tensors, torch.Tensor):
            return tensors.to(self.target_device)
        
        return tensors
    
    @abstractmethod
    def _process_impl(self, grads, params, optimizer_state=None):
        """Implementation helper."""

    def __call__(self, grads, params, optimizer_state=None):
        """Process gradients and return the processed result.
        
        Args:
            grads: List of gradient tensors
            params: List of parameter tensors (may be None for some strategies)
            optimizer_state: Dictionary containing optimizer states (optional)
            
        Returns:
            Processed gradients as a tensor
            
        Raises:
            NotImplementedError: This method must be implemented by subclasses
        """
        grads_same_device = self._ensure_same_device(grads)
        params_same_device = self._ensure_same_device(params) if params is not None else None
        if optimizer_state is not None:
            optimizer_state['avg'] = self._ensure_same_device(optimizer_state['avg'])
            optimizer_state['avg_sq'] = self._ensure_same_device(optimizer_state['avg_sq'])

        return self._process_impl(grads_same_device, params_same_device, optimizer_state)

class SGDProcessor(GradientProcessorStrategy):
    """Processor for standard SGD gradients.
    
    Simply concatenates gradients without further processing.
    """
    def _process_impl(self, grads, params, optimizer_state=None):
        """Process gradients using SGD method.
        
        Args:
            grads: List of gradient tensors
            params: List of parameter tensors (not used in SGD)
            optimizer_state: Not used in SGD
            
        Returns:
            Concatenated gradient tensor
        """
        return torch.cat(grads)

class SignGDProcessor(GradientProcessorStrategy):
    """Processor for SignGD algorithm.
    
    Takes the sign of each gradient element (direction only).
    """
    def _process_impl(self, grads, params, optimizer_state=None):
        """Process gradients using SignGD method.
        
        Args:
            grads: List of gradient tensors
            params: List of parameter tensors (not used in SignGD)
            optimizer_state: Not used in SignGD
            
        Returns:
            Sign of concatenated gradients (-1, 0, or 1 for each element)
        """
        return torch.sign(torch.cat(grads))

class AdamProcessor(GradientProcessorStrategy):
    """Processor for Adam optimizer gradients.
    
    Applies momentum and adaptive learning rate to gradients.
    """
    def _process_impl(self, grads, params, optimizer_state=None):
        """Process gradients using Adam method.
        
        Args:
            grads: List of gradient tensors
            params: List of parameter tensors (not used in Adam)
            optimizer_state: Dictionary containing 'avg', 'avg_sq', and hyperparameters
            
        Returns:
            Adam-processed gradient tensor
            
        Raises:
            ValueError: If optimizer_state is None
        """
        if optimizer_state is None:
            raise ValueError("optimizer_state is required for Adam gradient processing")
            
        vectorized_grads = torch.cat(grads)
        avg = optimizer_state['avg']
        avg_sq = optimizer_state['avg_sq']
        beta1 = optimizer_state.get('beta1', 0.9)
        beta2 = optimizer_state.get('beta2', 0.999)
        eps = optimizer_state.get('eps', 1e-8)
        
        # Update momentum estimates
        # avg.lerp_(vectorized_grads, torch.tensor(1.0 - beta1, dtype=avg.dtype, device=avg.device))
        avg.mul_(beta1).add_(vectorized_grads, alpha=(1.0 - beta1))
        avg_sq.mul_(beta2).addcmul_(vectorized_grads, vectorized_grads, value=1.0 - beta2)
        
        # Calculate Adam gradient
        denom = avg_sq.sqrt().add_(eps)
        processed_grads = torch.zeros_like(avg)
        processed_grads.addcdiv_(avg, denom, value=1.0)
        return processed_grads

class AdamWProcessor(GradientProcessorStrategy):
    """Processor for AdamW optimizer gradients.
    
    Advances the stored first and second moments with the current per-example
    gradient, preconditions the gradient, and adds decoupled weight decay.

    Paper reference: Appendix ``app:adamw`` defines the optimizer-space update
    signal ``Psi(z; theta_i)`` used by MONA.
    """
    def _process_impl(self, grads, params, optimizer_state=None):
        """Process gradients using AdamW method.
        
        Args:
            grads: List of gradient tensors
            params: List of parameter tensors (used for weight decay)
            optimizer_state: Dictionary containing 'avg', 'avg_sq', and hyperparameters
            
        Returns:
            AdamW-processed gradient tensor
            
        Raises:
            ValueError: If optimizer_state is None
        """
        if optimizer_state is None:
            raise ValueError("optimizer_state is required for AdamW gradient processing")

        vectorized_grads = torch.cat(grads)
        
        # Extract hyperparameters from optimizer state
        avg = optimizer_state['avg']
        avg_sq = optimizer_state['avg_sq']
        beta1 = optimizer_state.get('beta1', 0.9)
        beta2 = optimizer_state.get('beta2', 0.999)
        weight_decay = optimizer_state.get('weight_decay', 0.01)
        eps = optimizer_state.get('eps', 1e-8)
        
        # Appendix ``app:adamw``: form the hypothetical next first and second
        # moments by replacing the minibatch gradient with this example.
        # 1. Update first moment estimate (momentum)
        # avg.lerp_(vectorized_grads, torch.tensor(1.0 - beta1, dtype=avg.dtype, device=avg.device))
        avg.mul_(beta1).add_(vectorized_grads, alpha=(1.0 - beta1))
        # 2. Update second moment estimate (velocity)
        avg_sq.mul_(beta2).addcmul_(vectorized_grads, vectorized_grads, value=1.0 - beta2)
        
        # Appendix ``app:adamw``: apply adaptive second-moment preconditioning.
        # 3. Calculate denominator with epsilon
        denom = avg_sq.sqrt().add_(eps)
        
        # 4. Calculate Adam gradient
        processed_grads = torch.zeros_like(avg)
        processed_grads.addcdiv_(avg, denom, value=1.0)
        
        # Appendix ``app:adamw``: add the decoupled lambda * theta term.
        # 5. AdamW's decoupled weight decay
        if weight_decay > 0:
            vectorized_params = torch.cat(params)
            processed_grads.add_(vectorized_params, alpha=weight_decay)
        return processed_grads
    

def get_gradient_processor(grad_type):
    """Factory function to get the appropriate gradient processor strategy.
    
    Args:
        grad_type (str): The type of gradient processing to use ('sgd', 'signgd', 'adam', or 'adamw')
        
    Returns:
        GradientProcessorStrategy: An instance of the selected gradient processor
        
    Raises:
        ValueError: If an unsupported gradient type is specified
    """
    processors = {
        "sgd": SGDProcessor,
        "signgd": SignGDProcessor,
        "adam": AdamProcessor,
        "adamw": AdamWProcessor
        
    }
    
    if grad_type not in processors:
        raise ValueError(f" unknown gradient : {grad_type}")
    return processors[grad_type]



def setup_projector(grad_dim, proj_dim, device, dtype, proj_dtype=None):
    """Set up the fixed projection in Appendix Eq. ``eq:adamw_update``.

    The Rademacher projector implements the operation
    ``tilde(Psi) = R^T hat(Psi)`` used in Algorithm ``alg:core_exp`` Phase 1.
    """
    
    def _get_trak_projector(dev: torch.device):
        """Get appropriate TRAK projector based on device capabilities."""
        try:
            num_sms = torch.cuda.get_device_properties(dev.index).multi_processor_count
            import fast_jl

            # Test run to catch initialization issues
            fast_jl.project_rademacher_8(torch.zeros(8, 1_000, device=dev), 512, 0, num_sms)
            print("Using CudaProjector")
            return CudaProjector
        except (ImportError, RuntimeError, AttributeError) as e:
            raise RuntimeError(f"CudaProjector failed : {str(e)}. support CudaProjector.") from e

    projector_class = _get_trak_projector(device)

    
    if proj_dtype is None:
        proj_dtype = dtype
        if projector_class == CudaProjector and dtype == torch.bfloat16:
            print("CudaProjector is not supported bfloat16, using float32")
            proj_dtype = torch.float32

    common_args = {
        "grad_dim": grad_dim,
        "proj_dim": proj_dim,
        "seed": 0,
        "proj_type": ProjectionType.rademacher,
        "device": device,
        "dtype": proj_dtype,
        "block_size": 128,
    }

    if projector_class == CudaProjector:
        proj = projector_class(**common_args, max_batch_size=16)
    else:
        proj = projector_class(**common_args)

    proj.dtype = proj_dtype
    return proj



def load_optimizer_state(optimizer_path, grad_type, model, device, dtype, training_args=None):
    """
    Paper reference: Appendix ``app:adamw`` requires the global AdamW moments
    recorded along the actual training trajectory rather than moments reset
    independently for every example.
    
    Args:
        
    Returns:
    
"""
    
    def create_new_state():
        """Implementation helper."""
        if training_args is None:
            raise ValueError("training_args is required when creating new optimizer state")
            
        params = [p for n, p in model.named_parameters() if p.requires_grad]
        if not params:
            raise ValueError("Model has no parameters requiring gradients")
        
        total_params = sum(p.numel() for p in params)
        
        
        avg = torch.zeros(total_params, device=device, dtype=dtype)
        avg_sq = torch.zeros(total_params, device=device, dtype=dtype)
        
        return {
            "avg": avg,
            "avg_sq": avg_sq,
            "weight_decay": getattr(training_args, "weight_decay", 0.01 if grad_type == "adamw" else 0.0),
            "beta1": getattr(training_args, "adam_beta1", 0.9),
            "beta2": getattr(training_args, "adam_beta2", 0.999),
            "eps": getattr(training_args, "adam_epsilon", 1e-8)
        }
    
    def load_saved_state():
        """Implementation helper."""
        if not optimizer_path:
            raise ValueError("Optimizer path is required for adam/adamw gradient types")

        
        path = optimizer_path
        if os.path.isdir(path):
            path = os.path.join(path, "named_optimizer.pt")
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"Optimizer state file not found: {path}")
            
        try:
            saved_state = torch.load(path, map_location=device)
            
            
            if not (isinstance(saved_state, dict) and "param_groups" in saved_state and "state" in saved_state):
                raise RuntimeError(f"Invalid optimizer state format in {path}")

            param_groups = saved_state["param_groups"]
            optimizer_states = saved_state["state"]
            names = [n for n, p in model.named_parameters() if p.requires_grad]

            
            avg = torch.cat([optimizer_states[n]["exp_avg"].view(-1) for n in names])
            avg_sq = torch.cat([optimizer_states[n]["exp_avg_sq"].view(-1) for n in names])
            
            
            hyper_params = {
                "weight_decay": param_groups[0].get("weight_decay", 0.01 if grad_type == "adamw" else 0.0),
                "beta1": param_groups[0].get("betas", (0.9, 0.999))[0],
                "beta2": param_groups[0].get("betas", (0.9, 0.999))[1],
                "eps": param_groups[0].get("eps", 1e-8)
            }
            
            return {
                "avg": avg.to(device=device, dtype=dtype),
                "avg_sq": avg_sq.to(device=device, dtype=dtype),
                **hyper_params
            }
                
        except Exception as e:
            raise RuntimeError(f"Error loading optimizer state: {str(e)}") from e
    
    
    if optimizer_path == "pretrain":
        return create_new_state()
    else:
        return load_saved_state()



class GradCollector:
    """Collect MONA update features and per-example magnitude signals.

    Paper references: Appendix ``app:self`` and ``app:adamw``; Algorithm
    ``alg:core_exp`` Phase 1.  The collector shares one backward pass between
    the raw-gradient magnitude stream and the projected optimizer-space stream.
    """

    def __init__(self, model, projector, grad_type="sgd", parameter_filter=None, optimizer_state=None, compute_selfin=True, error_strategy="placeholder"):
        """Initialize the gradient collector.
        
        Args:
            model: The model to compute gradients for
            projector: Projector object for dimensionality reduction
            template: Template for computing loss
            grad_type: Type of gradient processing to apply ('sgd', 'signgd', 'adam', or 'adamw')
            parameter_filter: Function to filter which parameters to include
            optimizer_state: Dictionary containing optimizer states for Adam/AdamW
            compute_selfin: Whether to compute self-influence score
        """
        self.model = model
        self.projector = projector
        self.grad_type = grad_type
        self.parameter_filter = parameter_filter
        self.optimizer_state = optimizer_state
        self.compute_selfin = compute_selfin

        self.grad_processor = get_gradient_processor(grad_type)()

        self.grads = []
        self.norms = []

        self.error_strategy = error_strategy
        self.error_callback = None  

    def set_error_callback(self, callback):
        """Implementation helper."""
        self.error_callback = callback

    def __call__(self, data, batch_indices=None):
        batch_grads, batch_norms, oom_flag = self.collect_projected_gradients(data, batch_indices)
        if batch_grads is not None:
            self.grads.append(batch_grads.cpu())
            if self.compute_selfin:
                self.norms.extend(batch_norms)

        if oom_flag:
            self.clear_cuda_memory()

    def add_zero_placeholder(self):
        """Implementation helper."""
        if self.error_strategy != "placeholder":
            return  
    
        zero_grad = torch.zeros((1, self.projector.proj_dim), dtype=self.projector.dtype, device='cpu')
        self.grads.append(zero_grad)
        
        if self.compute_selfin:
            self.norms.append(0.0)  
        
        print(" add failed sample ")

    def get_grads(self):
        """Get the collected gradients and norms.
        
        Returns:
            tuple: (grads, norms)
                - grads: Tensor of collected gradients
                - norms: List of self-influence scores for each data item
        """
        if len(self.grads) == 0:
            return None, None
        
        # Concatenate all collected gradients
        all_grads = torch.cat(self.grads, dim=0)
        all_norms = self.norms if self.compute_selfin else None
        
        return all_grads, all_norms

    def clear_cuda_memory(self):
        """Implementation helper."""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            import gc
            gc.collect()
            if hasattr(self, 'clear_cache'):
                self.clear_cache()
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                cached = torch.cuda.memory_reserved() / 1024**3
                print(f" - : {allocated:.2f}GB, : {cached:.2f}GB")
        except Exception as cleanup_error:
            print(f" error : {cleanup_error}")

    def collect_projected_gradients(self, data_batch, batch_indices=None):
        """Compute and project gradients for a batch of data items.

        Paper reference: Appendix Eq. ``eq:adamw_update`` and Algorithm
        ``alg:core_exp`` Phase 1.  Projection happens only after the
        per-example optimizer-space vector has been formed.
        
        Args:
            data_list: List of data items to process
            
        Returns:
            tuple: (projected_grads, norm_list)
                - projected_grads: Tensor of projected gradients
                - norm_list: List of self-influence scores for each data item
        """
        grad_list, norm_list = [], []
        success_indices = []  
        failed_indices = []   

        
        oom_flag = False
        for i, data_item in enumerate(data_batch):
            try:
                vectorized_grad, self_influence_score = self.collect_gradients(data_item)
                grad_list.append(vectorized_grad)
                norm_list.append(self_influence_score)
                success_indices.append(i)  
            
            except Exception as e:
                batch_idx = batch_indices[i] if batch_indices else i
                failed_indices.append((i, batch_idx, e))

                if isinstance(e, (torch.cuda.OutOfMemoryError, RuntimeError)) and "out of memory" in str(e).lower():
                    oom_flag = True

                if self.error_callback:
                    self.error_callback(batch_idx, e)
                print(f"⚠️ sample {batch_idx} gradient computing : {str(e)[:100]}...")

        
        if grad_list:
            grads = torch.stack(grad_list)

            
            proj_dtype = self.projector.dtype
            if grads.dtype != proj_dtype:
                
                grads = grads.to(dtype=proj_dtype)

            # Appendix Eq. ``eq:adamw_update``: apply the fixed random matrix R.
            projected_grads = self.projector.project(grads, model_id=0)

        
        if not failed_indices:
            
            return projected_grads, norm_list, oom_flag
        
        elif self.error_strategy == "skip":
            
            print(f"status{len(failed_indices)} sample failed ")
            return None, norm_list, oom_flag
        
        elif self.error_strategy == "placeholder":
            
            print(f"status{len(failed_indices)} failed sample ")
            
            
            batch_size = len(data_batch)
            full_projected_grads = torch.zeros((batch_size, self.projector.proj_dim), 
                                            dtype=self.projector.dtype, device=self.projector.device)
            full_norm_list = [0.0] * batch_size
            
            
            for idx, success_idx in enumerate(success_indices):
                full_projected_grads[success_idx] = projected_grads[idx]
                full_norm_list[success_idx] = norm_list[idx]
            
            
            return full_projected_grads.cpu(), full_norm_list, oom_flag
        
        else:
            raise ValueError(f" unknown error processing : {self.error_strategy}")
    
    def collect_gradients(self, data_item):
        """Compute gradient for a single data item.
        
        Args:
            data_item: Data item containing conversation and possibly image reference
            
        Returns:
            tuple: (vectorized_grads, self_influence_score)
                - vectorized_grads: Processed gradients based on grad_type
                - self_influence_score: Gradient norm as float (self-influence)
        """
        # Execute forward and backward pass (includes model.zero_grad())
        self.training_step(data_item)

        
        vectorized_grads, self_influence_score = self.compute_gradients_and_influence('pixel_values' in data_item)

        return vectorized_grads, self_influence_score
    
    def compute_gradients_and_influence(self, has_image=True):
        """Collect gradients and compute self-influence score with a single parameter traversal.

        Paper reference: Appendix ``app:self`` records the raw-gradient
        magnitude during the same traversal used to construct the AdamW-space
        update feature in Appendix ``app:adamw``.
        
        Returns:
            tuple: (processed_grads, self_influence_score)
                - processed_grads: Processed gradients based on grad_type
                - self_influence_score: Gradient norm as float (self-influence) or None if not computed     
        """
        # Collect gradients and parameters
        grads = []
        params = []
        raw_grads = []
        
        
        none_grad_warnings = []
        nan_grad_warnings = []
        
        for n, p in self.model.named_parameters():
            if p.requires_grad and (self.parameter_filter is None or self.parameter_filter(n)):
                if p.grad is None:
                    grad = torch.zeros_like(p, device=p.device, dtype=p.dtype)
                    none_grad_warnings.append(n)
                else:
                    grad = p.grad.detach()
                    if torch.isnan(grad).any():
                        nan_grad_warnings.append(n)
                grads.append(grad.view(-1))
                params.append(p.detach().view(-1) if self.grad_type in ["adamw"] else None)
                raw_grads.append(grad)

        
        if has_image and len(none_grad_warnings) > 0:
            warnings.warn(f"status{len(none_grad_warnings)} parameter gradient None:{none_grad_warnings}")
        
        if len(nan_grad_warnings) > 0:
            warnings.warn(f"status{len(nan_grad_warnings)} parameter NaN gradient :{nan_grad_warnings}")

        # Appendix ``app:self``: record the per-checkpoint raw-gradient
        # magnitude before optimizer preconditioning and random projection.
        self_influence_score = self.compute_self_influence(raw_grads) if self.compute_selfin else None
        
        # Appendix ``app:adamw``: construct the optimizer-space update signal.
        processed_grads = self.grad_processor(grads, params, self.optimizer_state)
        
        return processed_grads, self_influence_score
    
    def compute_self_influence(self, grads):
        """Compute the per-checkpoint raw-gradient magnitude.

        Paper reference: Appendix ``app:self``. Checkpoint aggregation with
        normalized stage weights is implemented downstream in ``comp_score.py``.
        
        Args:
            grads: Computed gradients
            
        Returns:
            Gradient norm as float
        """
        # Calculate gradient norm
        if not grads:
            warnings.warn("No gradients found for self-influence calculation, returning 0.0")
            return 0.0

        first_device = grads[0].device
        grouped_grads = _group_tensors_by_device_and_dtype([[g.detach() for g in grads]])

        norms = []
        foreach = None
        norm_type = 2.0
        for ((device, _), ([grads], _)) in grouped_grads.items():
            if (foreach is None or foreach) and _has_foreach_support(grads, device=device):
                norms.extend(torch._foreach_norm(grads, norm_type))
            else:
                norms.extend([torch.linalg.vector_norm(g, norm_type) for g in grads])

        total_norm = torch.linalg.vector_norm(torch.stack([norm.to(first_device) for norm in norms]), norm_type)
        return float(total_norm)

    def training_step(self, inputs):
        """Execute forward and backward pass on the model with gradient reset.
        
        Args:
            model: The model to compute gradients for
            batch: Input batch data containing input_ids, images, and labels
            
        Returns:
            loss: The scalar loss value
        """
        self.model.train()
        # Reset gradients first
        self.model.zero_grad()

        # Forward pass
        loss = self.compute_loss(inputs)

        # Backward pass
        loss.backward()

        return loss.item()
    
    def compute_loss(self, inputs, return_outputs=False, num_items_in_batch=None):
        num_items_in_batch = (inputs['labels'] != -100).sum()

        loss_kwargs = {}
        labels = None
        
        loss_scale = inputs.pop('loss_scale', None)
        if loss_scale is not None:
            loss_kwargs['loss_scale'] = loss_scale

        outputs = self.model(**inputs)

        if labels is None:
            labels = inputs['labels']
            outputs.loss = outputs.loss.to(labels.device)
            # fix https://github.com/huggingface/transformers/issues/34263
            if num_items_in_batch is not None:
                outputs.loss = outputs.loss * (labels[:, 1:] != -100).sum() / num_items_in_batch

            if isinstance(outputs, dict) and 'loss' not in outputs:
                raise ValueError(
                    'The model did not return a loss from the inputs, only the following keys: '
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}.")
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs['loss'] if isinstance(outputs, dict) else outputs[0]

        return (loss, outputs) if return_outputs else loss

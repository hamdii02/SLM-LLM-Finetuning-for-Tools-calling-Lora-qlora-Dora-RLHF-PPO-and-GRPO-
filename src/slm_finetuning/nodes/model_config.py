"""Model configuration nodes for loading and preparing models."""

import logging
from typing import Any, Dict, Optional

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)


def create_quantization_config(
    load_in_4bit: bool = True,
    load_in_8bit: bool = False,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_compute_dtype: str = "bfloat16",
    bnb_4bit_use_double_quant: bool = True
) -> Optional[BitsAndBytesConfig]:
    """
    Create quantization config for QLoRA.
    
    Args:
        load_in_4bit: Whether to load model in 4-bit
        load_in_8bit: Whether to load model in 8-bit
        bnb_4bit_quant_type: Quantization type (nf4 or fp4)
        bnb_4bit_compute_dtype: Compute dtype for 4-bit base models
        bnb_4bit_use_double_quant: Whether to use nested quantization
        
    Returns:
        BitsAndBytesConfig or None if no quantization
    """
    if not (load_in_4bit or load_in_8bit):
        logger.info("No quantization enabled")
        return None
    
    compute_dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32
    }
    
    compute_dtype = compute_dtype_map.get(bnb_4bit_compute_dtype, torch.bfloat16)
    
    config = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant
    )
    
    logger.info(f"Created quantization config: 4bit={load_in_4bit}, 8bit={load_in_8bit}")
    return config


def load_base_model(
    model_name: str,
    quantization_config: Optional[BitsAndBytesConfig] = None,
    use_cache: bool = False,
    trust_remote_code: bool = True,
    torch_dtype: str = "bfloat16",
    attn_implementation: str = "eager",
    device_map: str = "auto"
) -> AutoModelForCausalLM:
    """
    Load base model from Hugging Face.
    
    Args:
        model_name: Model identifier
        quantization_config: Quantization configuration
        use_cache: Whether to use KV cache (should be False for training)
        trust_remote_code: Whether to trust remote code
        torch_dtype: Model dtype
        attn_implementation: Attention implementation
        device_map: Device mapping strategy
        
    Returns:
        Loaded model
    """
    logger.info(f"Loading base model: {model_name}")
    
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "auto": "auto"
    }
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        use_cache=use_cache,
        trust_remote_code=trust_remote_code,
        torch_dtype=dtype_map.get(torch_dtype, "auto"),
        attn_implementation=attn_implementation,
        device_map=device_map
    )
    
    logger.info(f"Model loaded on device: {model.device}")
    logger.info(f"Model dtype: {model.dtype}")
    
    return model


def create_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
    target_modules: str = "all-linear",
    modules_to_save: Optional[list] = None,
    use_dora: bool = False
) -> LoraConfig:
    """
    Create LoRA/DoRA configuration for PEFT.
    
    Args:
        r: LoRA rank
        lora_alpha: LoRA alpha parameter
        lora_dropout: Dropout probability
        bias: Bias training strategy
        task_type: Type of task
        target_modules: Which modules to apply LoRA to
        modules_to_save: Additional modules to save
        use_dora: Whether to use DoRA (Weight-Decomposed LoRA)
        
    Returns:
        LoraConfig object
    """
    config_type = "DoRA" if use_dora else "LoRA"
    logger.info(f"Creating {config_type} config: r={r}, alpha={lora_alpha}, dropout={lora_dropout}")
    
    # Handle target_modules
    if target_modules == "all-linear":
        target_modules = "all-linear"
    elif isinstance(target_modules, str):
        target_modules = [target_modules]
    
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type=task_type,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        use_dora=use_dora
    )
    
    return config


def prepare_model_for_lora_training(
    model: AutoModelForCausalLM,
    lora_config: LoraConfig,
    use_quantization: bool = False
) -> AutoModelForCausalLM:
    """
    Prepare model for LoRA/QLoRA/DoRA training.
    
    Args:
        model: Base model
        lora_config: LoRA configuration (with use_dora for DoRA)
        use_quantization: Whether quantization is enabled
        
    Returns:
        Model with LoRA/DoRA adapters
    """
    config_type = "DoRA" if getattr(lora_config, 'use_dora', False) else "LoRA"
    logger.info(f"Preparing model for {config_type} training")
    
    # If using quantization, prepare model for k-bit training
    if use_quantization:
        logger.info("Preparing model for k-bit training")
        model = prepare_model_for_kbit_training(model)
    
    # Enable gradient checkpointing to save memory
    model.gradient_checkpointing_enable()
    
    # Add LoRA adapters
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / all_params
    
    logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_percent:.2f}%)")
    logger.info(f"Total parameters: {all_params:,}")
    
    return model


def setup_model_and_config(
    model_name: str,
    use_quantization: bool = False,
    quantization_params: Optional[Dict[str, Any]] = None,
    model_params: Optional[Dict[str, Any]] = None,
    lora_params: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Complete model setup with quantization and LoRA/DoRA.
    
    Args:
        model_name: Model identifier
        use_quantization: Whether to use quantization
        quantization_params: Quantization parameters
        model_params: Model loading parameters
        lora_params: LoRA/DoRA configuration parameters (use_dora=True for DoRA)
        
    Returns:
        Dictionary with model, lora_config, and tokenizer
    """
    quantization_params = quantization_params or {}
    model_params = model_params or {}
    lora_params = lora_params or {}
    
    # Create quantization config if needed
    quantization_config = None
    if use_quantization:
        quantization_config = create_quantization_config(**quantization_params)
    
    # Load base model
    model = load_base_model(
        model_name,
        quantization_config=quantization_config,
        **model_params
    )
    
    # Create LoRA config
    lora_config = create_lora_config(**lora_params)
    
    # Prepare model with LoRA
    model = prepare_model_for_lora_training(
        model,
        lora_config,
        use_quantization=use_quantization
    )
    
    return {
        "model": model,
        "lora_config": lora_config
    }

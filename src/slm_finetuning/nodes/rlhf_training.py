"""RLHF and GRPO training nodes for advanced finetuning."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Callable

from datasets import Dataset
from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM
from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
from trl import GRPOConfig, GRPOTrainer
from peft import PeftModel
import torch

logger = logging.getLogger(__name__)


def load_sft_model_for_rl(
    base_model_name: str,
    sft_adapter_path: Optional[str],
    model_kwargs: Dict[str, Any],
    use_quantization: bool = False,
    quantization_config: Optional[Dict] = None
) -> Any:
    """
    Load a pre-trained SFT model (with adapters) for RL training.
    
    Args:
        base_model_name: Base model name/path
        sft_adapter_path: Path to SFT LoRA adapters (if None, load base model)
        model_kwargs: Model loading arguments
        use_quantization: Whether to use quantization
        quantization_config: Quantization configuration
        
    Returns:
        Model with SFT adapters loaded (if provided)
    """
    from slm_finetuning.nodes.model_config import (
        create_quantization_config,
        load_base_model
    )
    
    if sft_adapter_path is None or sft_adapter_path == "":
        logger.info("No SFT adapter path provided, starting from base model")
        # Load base model
        quant_config = None
        if use_quantization and quantization_config:
            quant_config = create_quantization_config(**quantization_config)
        
        model = load_base_model(
            model_name=base_model_name,
            quantization_config=quant_config,
            **model_kwargs
        )
        return model
    
    logger.info(f"Loading SFT model from {sft_adapter_path} for RL training")
    
    # Load base model
    quant_config = None
    if use_quantization and quantization_config:
        quant_config = create_quantization_config(**quantization_config)
    
    base_model = load_base_model(
        model_name=base_model_name,
        quantization_config=quant_config,
        **model_kwargs
    )
    
    # Load SFT adapters
    model = PeftModel.from_pretrained(
        base_model,
        sft_adapter_path,
        is_trainable=True
    )
    
    logger.info("SFT model loaded successfully")
    return model


def create_value_head_model(
    model: Any,
    **kwargs
) -> AutoModelForCausalLMWithValueHead:
    """
    Wrap model with value head for PPO training.
    
    Args:
        model: Base model (with LoRA adapters)
        **kwargs: Additional arguments
        
    Returns:
        Model with value head for RLHF
    """
    logger.info("Creating model with value head for PPO/RLHF")
    
    value_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        model,
        **kwargs
    )
    
    return value_model


def create_ppo_config(
    output_dir: str,
    learning_rate: float = 1.41e-5,
    batch_size: int = 8,
    mini_batch_size: int = 1,
    gradient_accumulation_steps: int = 1,
    ppo_epochs: int = 4,
    max_grad_norm: float = 0.5,
    init_kl_coef: float = 0.2,
    target_kl: float = 6.0,
    adap_kl_ctrl: bool = True,
    seed: int = 0,
    **kwargs
) -> PPOConfig:
    """
    Create PPO configuration for RLHF training.
    
    Args:
        output_dir: Directory to save checkpoints
        learning_rate: Learning rate for PPO
        batch_size: Batch size for PPO updates
        mini_batch_size: Mini-batch size for gradient updates
        gradient_accumulation_steps: Number of gradient accumulation steps
        ppo_epochs: Number of optimization epochs per batch
        max_grad_norm: Maximum gradient norm for clipping
        init_kl_coef: Initial KL coefficient for KL divergence
        target_kl: Target KL divergence
        adap_kl_ctrl: Whether to use adaptive KL control
        seed: Random seed
        **kwargs: Additional arguments
        
    Returns:
        PPOConfig object
    """
    logger.info(f"Creating PPO config with learning_rate={learning_rate}")
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    ppo_config = PPOConfig(
        model_name=output_dir,
        learning_rate=learning_rate,
        batch_size=batch_size,
        mini_batch_size=mini_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        ppo_epochs=ppo_epochs,
        max_grad_norm=max_grad_norm,
        init_kl_coef=init_kl_coef,
        target=target_kl,
        adap_kl_ctrl=adap_kl_ctrl,
        seed=seed,
        **kwargs
    )
    
    return ppo_config


def create_grpo_config(
    output_dir: str,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 4,
    learning_rate: float = 5e-7,
    lr_scheduler_type: str = "cosine",
    warmup_ratio: float = 0.1,
    gradient_accumulation_steps: int = 4,
    gradient_checkpointing: bool = True,
    num_generation_per_prompt: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.9,
    bf16: bool = True,
    fp16: bool = False,
    logging_steps: int = 10,
    save_steps: int = 100,
    seed: int = 0,
    **kwargs
) -> GRPOConfig:
    """
    Create GRPO configuration for Group Relative Policy Optimization.
    
    Args:
        output_dir: Directory to save checkpoints
        num_train_epochs: Number of training epochs
        per_device_train_batch_size: Batch size per device
        learning_rate: Learning rate
        lr_scheduler_type: Type of learning rate scheduler
        warmup_ratio: Ratio of warmup steps
        gradient_accumulation_steps: Number of gradient accumulation steps
        gradient_checkpointing: Whether to use gradient checkpointing
        num_generation_per_prompt: Number of responses to generate per prompt
        max_new_tokens: Maximum new tokens to generate
        temperature: Sampling temperature
        bf16: Whether to use bfloat16 training
        fp16: Whether to use fp16 training
        logging_steps: Log every N steps
        save_steps: Save checkpoint every N steps
        seed: Random seed
        **kwargs: Additional arguments
        
    Returns:
        GRPOConfig object
    """
    logger.info(f"Creating GRPO config with learning_rate={learning_rate}")
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    grpo_config = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        warmup_ratio=warmup_ratio,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=gradient_checkpointing,
        num_generation_per_prompt=num_generation_per_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        bf16=bf16,
        fp16=fp16,
        logging_steps=logging_steps,
        logging_strategy="steps",
        save_steps=save_steps,
        seed=seed,
        remove_unused_columns=False,
        **kwargs
    )
    
    logger.info(f"GRPO will generate {num_generation_per_prompt} responses per prompt")
    
    return grpo_config


def create_reward_function(
    reward_model_name: Optional[str] = None,
    custom_reward_fn: Optional[Callable] = None
) -> Callable:
    """
    Create reward function for RLHF.
    
    Args:
        reward_model_name: Name of pretrained reward model
        custom_reward_fn: Custom reward function
        
    Returns:
        Reward function
    """
    if custom_reward_fn is not None:
        logger.info("Using custom reward function")
        return custom_reward_fn
    
    if reward_model_name is not None:
        logger.info(f"Loading reward model: {reward_model_name}")
        # Load pretrained reward model
        from transformers import pipeline
        reward_pipe = pipeline("sentiment-analysis", model=reward_model_name)
        
        def reward_fn(texts):
            rewards = []
            for text in texts:
                result = reward_pipe(text)[0]
                reward = result['score'] if result['label'] == 'POSITIVE' else -result['score']
                rewards.append(reward)
            return rewards
        
        return reward_fn
    
    # Default simple reward function based on length and format
    def default_reward_fn(texts):
        """Simple reward based on response quality."""
        rewards = []
        for text in texts:
            reward = 0.0
            # Reward for proper JSON format
            if '{' in text and '}' in text:
                reward += 0.5
            if '"function_name"' in text:
                reward += 0.3
            if '"parameters"' in text:
                reward += 0.2
            # Penalty for very short or very long responses
            length = len(text.split())
            if length < 5:
                reward -= 0.2
            elif length > 200:
                reward -= 0.3
            
            rewards.append(reward)
        
        return rewards
    
    logger.info("Using default reward function")
    return default_reward_fn


def train_with_ppo(
    model: Any,
    ref_model: Any,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    ppo_config: PPOConfig,
    reward_fn: Callable,
    generation_kwargs: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Train model using PPO for RLHF.
    
    Args:
        model: Model with value head
        ref_model: Reference model (frozen)
        tokenizer: Tokenizer
        dataset: Training dataset with prompts
        ppo_config: PPO configuration
        reward_fn: Reward function
        generation_kwargs: Generation parameters
        
    Returns:
        Dictionary with trainer and metrics
    """
    logger.info("Initializing PPO Trainer for RLHF")
    logger.info(f"Training samples: {len(dataset)}")
    
    if generation_kwargs is None:
        generation_kwargs = {
            "max_new_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True
        }
    
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset
    )
    
    logger.info("Starting PPO training...")
    
    # Training loop
    for epoch in range(ppo_config.ppo_epochs):
        for batch in ppo_trainer.dataloader:
            # Get prompts
            query_tensors = batch["input_ids"]
            
            # Generate responses
            response_tensors = ppo_trainer.generate(
                query_tensors,
                return_prompt=False,
                **generation_kwargs
            )
            
            # Decode for reward calculation
            batch_texts = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
            
            # Calculate rewards
            rewards = [torch.tensor(r) for r in reward_fn(batch_texts)]
            
            # Update model
            stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
            
            if epoch == 0:
                ppo_trainer.log_stats(stats, batch, rewards)
    
    logger.info("PPO training completed!")
    
    # Save model
    logger.info(f"Saving PPO model to {ppo_config.model_name}")
    ppo_trainer.save_pretrained(ppo_config.model_name)
    
    return {
        "trainer": ppo_trainer,
        "model": model
    }


def train_with_grpo(
    model: Any,
    tokenizer: AutoTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    grpo_config: GRPOConfig,
    reward_fn: Callable
) -> Dict[str, Any]:
    """
    Train model using GRPO (Group Relative Policy Optimization).
    
    Args:
        model: Model to train (with LoRA adapters)
        tokenizer: Tokenizer
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        grpo_config: GRPO configuration
        reward_fn: Reward function
        
    Returns:
        Dictionary with trainer and training metrics
    """
    logger.info("Initializing GRPO Trainer")
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Evaluation samples: {len(eval_dataset)}")
    
    grpo_trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        reward_function=reward_fn
    )
    
    logger.info("Starting GRPO training...")
    train_result = grpo_trainer.train()
    
    logger.info("GRPO training completed!")
    logger.info(f"Training loss: {train_result.training_loss:.4f}")
    
    # Save the final model
    logger.info(f"Saving model to {grpo_config.output_dir}")
    grpo_trainer.save_model()
    
    # Get training metrics
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    metrics["eval_samples"] = len(eval_dataset)
    
    return {
        "trainer": grpo_trainer,
        "metrics": metrics,
        "model": model
    }


def run_rlhf_ppo_pipeline(
    model_dict: Dict[str, Any],
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    ppo_config: Dict[str, Any],
    reward_config: Dict[str, Any],
    final_model_dir: str,
    use_sft_model: bool = False,
    sft_model_path: Optional[str] = None,
    base_model_name: Optional[str] = None,
    model_kwargs: Optional[Dict] = None,
    use_quantization: bool = False,
    quantization_config: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Complete RLHF PPO training pipeline.
    
    Args:
        model_dict: Dictionary with model and lora_config (used if use_sft_model=False)
        tokenizer: Tokenizer
        dataset: Training dataset with prompts
        ppo_config: PPO configuration
        reward_config: Reward function configuration
        final_model_dir: Directory to save final model
        use_sft_model: Whether to load pre-trained SFT model
        sft_model_path: Path to SFT model adapters
        base_model_name: Base model name (required if use_sft_model=True)
        model_kwargs: Model loading kwargs
        use_quantization: Whether to use quantization
        quantization_config: Quantization config
        
    Returns:
        Dictionary with training results
    """
    # Load model (either from model_dict or SFT path)
    if use_sft_model and sft_model_path:
        logger.info(f"Loading SFT model for RLHF from: {sft_model_path}")
        model = load_sft_model_for_rl(
            base_model_name=base_model_name,
            sft_adapter_path=sft_model_path,
            model_kwargs=model_kwargs or {},
            use_quantization=use_quantization,
            quantization_config=quantization_config
        )
    else:
        logger.info("Using model from model_dict (starting from base model)")
        model = model_dict["model"]
    
    # Create value head model
    value_model = create_value_head_model(model)
    
    # Create reference model (frozen copy)
    ref_model = create_value_head_model(model)
    ref_model.eval()
    
    # Create PPO config
    config = create_ppo_config(**ppo_config)
    
    # Create reward function
    reward_fn = create_reward_function(**reward_config)
    
    # Train with PPO
    train_result = train_with_ppo(
        model=value_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        ppo_config=config,
        reward_fn=reward_fn
    )
    
    return {
        "model": train_result["model"],
        "model_path": final_model_dir
    }


def run_grpo_pipeline(
    model_dict: Dict[str, Any],
    tokenizer: AutoTokenizer,
    datasets: Dict[str, Dataset],
    grpo_config: Dict[str, Any],
    reward_config: Dict[str, Any],
    final_model_dir: str,
    use_sft_model: bool = False,
    sft_model_path: Optional[str] = None,
    base_model_name: Optional[str] = None,
    model_kwargs: Optional[Dict] = None,
    use_quantization: bool = False,
    quantization_config: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Complete GRPO training pipeline.
    
    Args:
        model_dict: Dictionary with model and lora_config (used if use_sft_model=False)
        tokenizer: Tokenizer
        datasets: Dictionary with train/val datasets
        grpo_config: GRPO configuration
        reward_config: Reward function configuration
        final_model_dir: Directory to save final model
        use_sft_model: Whether to load pre-trained SFT model
        sft_model_path: Path to SFT model adapters
        base_model_name: Base model name (required if use_sft_model=True)
        model_kwargs: Model loading kwargs
        use_quantization: Whether to use quantization
        quantization_config: Quantization config
        
    Returns:
        Dictionary with training results
    """
    # Load model (either from model_dict or SFT path)
    if use_sft_model and sft_model_path:
        logger.info(f"Loading SFT model for GRPO from: {sft_model_path}")
        model = load_sft_model_for_rl(
            base_model_name=base_model_name,
            sft_adapter_path=sft_model_path,
            model_kwargs=model_kwargs or {},
            use_quantization=use_quantization,
            quantization_config=quantization_config
        )
    else:
        logger.info("Using model from model_dict (starting from base model)")
        model = model_dict["model"]
    
    # Create GRPO config
    config = create_grpo_config(**grpo_config)
    
    # Create reward function
    reward_fn = create_reward_function(**reward_config)
    
    # Train with GRPO
    train_result = train_with_grpo(
        model=model,
        tokenizer=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        grpo_config=config,
        reward_fn=reward_fn
    )
    
    # Save final model
    from .training import save_model_and_adapters
    saved_path = save_model_and_adapters(
        model=train_result["model"],
        tokenizer=tokenizer,
        output_dir=final_model_dir,
        adapter_only=True
    )
    
    return {
        "metrics": train_result["metrics"],
        "model_path": saved_path
    }

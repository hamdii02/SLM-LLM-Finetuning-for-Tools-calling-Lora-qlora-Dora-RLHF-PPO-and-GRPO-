"""Training nodes for finetuning with LoRA/QLoRA."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from datasets import Dataset
from transformers import AutoTokenizer, TrainingArguments
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

logger = logging.getLogger(__name__)


def create_training_arguments(
    output_dir: str,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 8,
    per_device_eval_batch_size: int = 8,
    learning_rate: float = 2.5e-5,
    lr_scheduler_type: str = "cosine",
    warmup_ratio: float = 0.2,
    gradient_accumulation_steps: int = 4,
    gradient_checkpointing: bool = True,
    bf16: bool = True,
    fp16: bool = False,
    logging_steps: int = 1,
    eval_strategy: str = "steps",
    eval_steps: int = 1,
    save_steps: int = 10,
    save_total_limit: int = 2,
    load_best_model_at_end: bool = True,
    report_to: str = "none",
    seed: int = 0,
    **kwargs
) -> TrainingArguments:
    """
    Create training arguments for the Trainer.
    
    Args:
        output_dir: Directory to save checkpoints
        num_train_epochs: Number of training epochs
        per_device_train_batch_size: Training batch size per device
        per_device_eval_batch_size: Evaluation batch size per device
        learning_rate: Learning rate
        lr_scheduler_type: Type of learning rate scheduler
        warmup_ratio: Ratio of warmup steps
        gradient_accumulation_steps: Number of gradient accumulation steps
        gradient_checkpointing: Whether to use gradient checkpointing
        bf16: Whether to use bfloat16 training
        fp16: Whether to use fp16 training
        logging_steps: Log every N steps
        eval_strategy: Evaluation strategy
        eval_steps: Evaluate every N steps
        save_steps: Save checkpoint every N steps
        save_total_limit: Maximum number of checkpoints to keep
        load_best_model_at_end: Whether to load best model at end
        report_to: Where to report metrics
        seed: Random seed
        **kwargs: Additional arguments
        
    Returns:
        TrainingArguments object
    """
    logger.info(f"Creating training arguments with output_dir={output_dir}")
    
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        warmup_ratio=warmup_ratio,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16,
        fp16=fp16,
        logging_steps=logging_steps,
        logging_strategy="steps",
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        load_best_model_at_end=load_best_model_at_end,
        report_to=report_to,
        seed=seed,
        remove_unused_columns=True,
        **kwargs
    )
    
    logger.info(f"Training for {num_train_epochs} epochs with lr={learning_rate}")
    
    return training_args


def create_data_collator(
    tokenizer: AutoTokenizer,
    response_template: str,
    train_on_completion_only: bool = True
) -> Optional[DataCollatorForCompletionOnlyLM]:
    """
    Create data collator for training on completions only.
    
    Args:
        tokenizer: Tokenizer
        response_template: Response template string to identify completions
        train_on_completion_only: Whether to train only on completions
        
    Returns:
        DataCollator or None
    """
    if not train_on_completion_only:
        logger.info("Training on full sequences (not completion only)")
        return None
    
    logger.info(f"Creating completion-only data collator with template: {response_template}")
    
    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer
    )
    
    return data_collator


def train_model(
    model: Any,
    tokenizer: AutoTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    training_args: TrainingArguments,
    data_collator: Optional[Any] = None,
    max_seq_length: int = 512,
    packing: bool = False
) -> Dict[str, Any]:
    """
    Train the model using SFTTrainer.
    
    Args:
        model: Model to train (with LoRA adapters)
        tokenizer: Tokenizer
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        training_args: Training arguments
        data_collator: Data collator (optional)
        max_seq_length: Maximum sequence length
        packing: Whether to use packing
        
    Returns:
        Dictionary with trainer and training metrics
    """
    logger.info("Initializing SFTTrainer")
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Evaluation samples: {len(eval_dataset)}")
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        max_seq_length=max_seq_length,
        packing=packing,
        dataset_text_field="text"  # Column containing formatted text
    )
    
    logger.info("Starting training...")
    train_result = trainer.train()
    
    logger.info("Training completed!")
    logger.info(f"Training loss: {train_result.training_loss:.4f}")
    
    # Save the final model
    logger.info(f"Saving model to {training_args.output_dir}")
    trainer.save_model()
    
    # Get training metrics
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    metrics["eval_samples"] = len(eval_dataset)
    
    return {
        "trainer": trainer,
        "metrics": metrics,
        "model": model
    }


def save_model_and_adapters(
    model: Any,
    tokenizer: AutoTokenizer,
    output_dir: str,
    adapter_only: bool = True
) -> str:
    """
    Save the finetuned model or adapters.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        output_dir: Output directory
        adapter_only: Whether to save only adapters
        
    Returns:
        Path to saved model
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if adapter_only:
        logger.info(f"Saving LoRA adapters to {output_dir}")
        model.save_pretrained(output_dir)
    else:
        logger.info(f"Saving full model to {output_dir}")
        # Merge adapters and save full model
        model = model.merge_and_unload()
        model.save_pretrained(output_dir)
    
    # Save tokenizer
    tokenizer.save_pretrained(output_dir)
    
    logger.info(f"Model saved successfully to {output_dir}")
    return str(output_path)


def run_training_pipeline(
    model_dict: Dict[str, Any],
    tokenizer: AutoTokenizer,
    datasets: Dict[str, Dataset],
    training_config: Dict[str, Any],
    data_collator_config: Dict[str, Any],
    final_model_dir: str
) -> Dict[str, Any]:
    """
    Complete training pipeline.
    
    Args:
        model_dict: Dictionary with model and lora_config
        tokenizer: Tokenizer
        datasets: Dictionary with train/val datasets
        training_config: Training configuration
        data_collator_config: Data collator configuration
        final_model_dir: Directory to save final model
        
    Returns:
        Dictionary with training results
    """
    # Extract model
    model = model_dict["model"]
    
    # Create training arguments
    training_args = create_training_arguments(**training_config)
    
    # Create data collator
    data_collator = create_data_collator(
        tokenizer=tokenizer,
        **data_collator_config
    )
    
    # Train model
    train_result = train_model(
        model=model,
        tokenizer=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        training_args=training_args,
        data_collator=data_collator
    )
    
    # Save final model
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

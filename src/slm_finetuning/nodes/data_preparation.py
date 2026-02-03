"""Data preparation nodes for tokenization and formatting."""

import logging
from typing import Any, Dict, List

from datasets import Dataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def load_tokenizer(model_name: str, **kwargs) -> AutoTokenizer:
    """
    Load tokenizer from Hugging Face.
    
    Args:
        model_name: Model identifier on Hugging Face
        **kwargs: Additional arguments for tokenizer
        
    Returns:
        Loaded tokenizer
    """
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    return tokenizer


def format_chat_template(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    prompt_column: str = "prompt",
    response_column: str = "response"
) -> Dataset:
    """
    Format dataset using chat template.
    
    Args:
        dataset: Input dataset
        tokenizer: Tokenizer with chat template
        system_prompt: System prompt for the assistant
        prompt_column: Column name for user prompts
        response_column: Column name for assistant responses
        
    Returns:
        Dataset with formatted text
    """
    def format_conversation(example):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example[prompt_column]},
            {"role": "assistant", "content": example[response_column]}
        ]
        
        # Apply chat template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        
        return {"text": text}
    
    logger.info(f"Formatting {len(dataset)} examples with chat template")
    formatted_dataset = dataset.map(
        format_conversation,
        remove_columns=dataset.column_names,
        desc="Formatting with chat template"
    )
    
    return formatted_dataset


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    max_length: int = 512
) -> Dataset:
    """
    Tokenize dataset for training.
    
    Args:
        dataset: Formatted dataset with 'text' column
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        
    Returns:
        Tokenized dataset
    """
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding=False,  # Will be done by data collator
        )
    
    logger.info(f"Tokenizing dataset with max_length={max_length}")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing"
    )
    
    return tokenized_dataset


def prepare_datasets_for_training(
    datasets_dict: Dict[str, Dataset],
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_length: int = 512,
    prompt_column: str = "prompt",
    response_column: str = "response"
) -> Dict[str, Dataset]:
    """
    Prepare all dataset splits for training.
    
    Args:
        datasets_dict: Dictionary with train/val/test datasets
        tokenizer: Tokenizer to use
        system_prompt: System prompt
        max_length: Maximum sequence length
        prompt_column: Column name for prompts
        response_column: Column name for responses
        
    Returns:
        Dictionary with prepared datasets
    """
    prepared_datasets = {}
    
    for split_name, dataset in datasets_dict.items():
        logger.info(f"Preparing {split_name} dataset")
        
        # Format with chat template
        formatted = format_chat_template(
            dataset,
            tokenizer,
            system_prompt,
            prompt_column,
            response_column
        )
        
        # Note: We don't tokenize here as SFTTrainer will handle it
        # Just keep the formatted text
        prepared_datasets[split_name] = formatted
    
    return prepared_datasets

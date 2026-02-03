"""Inference nodes for generating predictions."""

import json
import logging
import time
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

logger = logging.getLogger(__name__)


class FirstTokenLogitsProcessor(LogitsProcessor):
    """Logits processor to capture time of first token generation."""
    
    def __init__(self):
        self.first_token_time = None
    
    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.first_token_time is None:
            self.first_token_time = time.time()
        return scores


def load_finetuned_model(
    model_path: str,
    base_model_name: str = None,
    device_map: str = "auto"
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load finetuned model with adapters.
    
    Args:
        model_path: Path to saved model/adapters
        base_model_name: Base model name (if loading adapters only)
        device_map: Device mapping
        
    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading model from {model_path}")
    
    try:
        # Try loading as full model
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=torch.bfloat16
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        logger.info("Loaded full finetuned model")
    except Exception as e:
        # Load as adapters
        if base_model_name is None:
            raise ValueError("base_model_name required when loading adapters") from e
        
        logger.info(f"Loading base model: {base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map=device_map,
            torch_dtype=torch.bfloat16
        )
        
        logger.info(f"Loading adapters from {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        logger.info("Loaded model with LoRA adapters")
    
    return model, tokenizer


def postprocess_output(raw_output: str) -> Dict[str, Any]:
    """
    Convert model output into structured dictionary format.
    
    Args:
        raw_output: Raw text output from model
        
    Returns:
        Structured dictionary with function_name and parameters
    """
    try:
        parsed_output = json.loads(raw_output)
        if isinstance(parsed_output, dict) and "function_name" in parsed_output:
            return parsed_output
    except json.JSONDecodeError:
        pass
    
    # Fallback for malformed output
    return {
        "function_name": "unknown_function",
        "parameters": {"raw_response": raw_output}
    }


def calculate_metrics(
    prompt_tokens: int,
    completion_tokens: int,
    time_to_first_token: float,
    total_time: float
) -> Dict[str, float]:
    """
    Calculate inference performance metrics.
    
    Args:
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens
        time_to_first_token: Time to first token in seconds
        total_time: Total inference time in seconds
        
    Returns:
        Dictionary of metrics
    """
    tokens_per_second = completion_tokens / total_time if total_time > 0 else 0
    
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "time_to_first_token": time_to_first_token,
        "total_time": total_time,
        "tokens_per_second": tokens_per_second
    }


def run_single_inference(
    query: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_new_tokens: int = 256
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Run inference on a single query.
    
    Args:
        query: User query
        model: Finetuned model
        tokenizer: Tokenizer
        system_prompt: System prompt
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        Tuple of (formatted_output, metrics)
    """
    # Set pad token if not already set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    
    # Prepare input with attention mask
    inputs = tokenizer.apply_chat_template(
        messages,
        truncation=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )
    
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)
    
    prompt_tokens = input_ids.shape[1]
    
    # Initialize first token processor
    first_token_processor = FirstTokenLogitsProcessor()
    
    # Start timing
    start_time = time.time()
    
    # Generate with attention mask
    completion_tokens = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        top_k=50,
        pad_token_id=tokenizer.pad_token_id,
        logits_processor=LogitsProcessorList([first_token_processor])
    )
    
    # Calculate timing
    time_to_first_token = (
        first_token_processor.first_token_time - start_time
        if first_token_processor.first_token_time
        else None
    )
    total_time = time.time() - start_time
    
    # Decode output
    num_completion_tokens = completion_tokens.shape[1] - input_ids.shape[1]
    raw_output = tokenizer.decode(
        completion_tokens[0][input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    # Post-process
    formatted_output = postprocess_output(raw_output)
    metrics = calculate_metrics(
        prompt_tokens,
        num_completion_tokens,
        time_to_first_token,
        total_time
    )
    
    return formatted_output, metrics


def run_batch_inference(
    queries: List[str],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_new_tokens: int = 256
) -> List[Tuple[Dict[str, Any], Dict[str, float]]]:
    """
    Run inference on multiple queries.
    
    Args:
        queries: List of user queries
        model: Finetuned model
        tokenizer: Tokenizer
        system_prompt: System prompt
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        List of (formatted_output, metrics) tuples
    """
    results = []
    
    logger.info(f"Running inference on {len(queries)} queries")
    
    for query in tqdm(queries, desc="Running inference"):
        output, metrics = run_single_inference(
            query,
            model,
            tokenizer,
            system_prompt,
            max_new_tokens
        )
        results.append((output, metrics))
    
    return results


def generate_predictions(
    model_path: str,
    data_splits: Dict[str, pd.DataFrame],
    system_prompt: str,
    base_model_name: str = None,
    prompt_column: str = "prompt",
    max_new_tokens: int = 256
) -> pd.DataFrame:
    """
    Generate predictions on test dataset.
    
    Args:
        model_path: Path to finetuned model
        data_splits: Dictionary with train/val/test DataFrames
        system_prompt: System prompt
        base_model_name: Base model name (for adapter loading)
        prompt_column: Column containing prompts
        max_new_tokens: Maximum tokens to generate
        
    Returns:
        DataFrame with predictions and metrics
    """
    # Extract test dataset
    test_dataset = data_splits['test']
    logger.info(f"Running inference on {len(test_dataset)} test samples")
    logger.info(f"Test dataset shape: {test_dataset.shape}")
    logger.info(f"Test dataset columns: {list(test_dataset.columns)}")
    
    # Load model
    model, tokenizer = load_finetuned_model(model_path, base_model_name)
    
    # Extract queries
    queries = test_dataset[prompt_column].tolist()
    logger.info(f"Extracted {len(queries)} queries")
    
    # Run inference
    results = run_batch_inference(
        queries,
        model,
        tokenizer,
        system_prompt,
        max_new_tokens
    )
    
    # Parse results
    predictions = [r[0] for r in results]
    metrics = [r[1] for r in results]
    logger.info(f"Generated {len(predictions)} predictions from {len(results)} results")
    
    # Create output dataframe - reset index to avoid mismatch with metrics DataFrame
    output_df = test_dataset.reset_index(drop=True).copy()
    logger.info(f"Created output_df with shape: {output_df.shape}")
    output_df["prediction"] = predictions
    logger.info(f"After adding predictions, shape: {output_df.shape}")
    
    # Add metrics
    metrics_df = pd.DataFrame(metrics)
    logger.info(f"Metrics DF shape: {metrics_df.shape}")
    output_df = pd.concat([output_df, metrics_df], axis=1)
    logger.info(f"After concat with metrics, shape: {output_df.shape}")
    
    logger.info(f"Generated {len(output_df)} predictions")
    
    return output_df


def save_predictions(
    predictions_df: pd.DataFrame,
    output_path: str,
    jsonl_path: str = None
) -> str:
    """
    Save predictions to file.
    
    Args:
        predictions_df: DataFrame with predictions
        output_path: Path to save CSV
        jsonl_path: Optional path to save JSONL
        
    Returns:
        Output path
    """
    # Save CSV
    predictions_df.to_csv(output_path, index=False)
    logger.info(f"Saved predictions to {output_path}")
    
    # Save JSONL if requested
    if jsonl_path:
        with open(jsonl_path, 'w') as f:
            for pred in predictions_df["prediction"]:
                f.write(json.dumps(pred) + "\n")
        logger.info(f"Saved JSONL predictions to {jsonl_path}")
    
    return output_path

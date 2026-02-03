"""Evaluation nodes for computing metrics on predictions."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def load_function_specs_for_eval(function_spec_path: str) -> Dict[str, Any]:
    """
    Load function specifications for evaluation.
    
    Args:
        function_spec_path: Path to function spec JSON
        
    Returns:
        Dictionary mapping function names to specs
    """
    with open(function_spec_path, 'r') as f:
        specs = json.load(f)
    
    # Create lookup dictionary
    function_specs = {}
    for spec in specs:
        if "function" in spec:
            func = spec["function"]
            function_specs[func["name"]] = func
    
    logger.info(f"Loaded {len(function_specs)} function specifications")
    return function_specs


def calculate_function_accuracy(
    predictions_df: pd.DataFrame,
    ground_truth_column: str = "function_name",
    prediction_column: str = "prediction"
) -> Dict[str, float]:
    """
    Calculate function name accuracy.
    
    Args:
        predictions_df: DataFrame with predictions
        ground_truth_column: Column with ground truth function names
        prediction_column: Column with predictions (dict format)
        
    Returns:
        Dictionary with accuracy metrics
    """
    # Extract predicted function names
    predicted_functions = []
    for pred in predictions_df[prediction_column]:
        if isinstance(pred, dict):
            predicted_functions.append(pred.get("function_name", "unknown"))
        else:
            predicted_functions.append("unknown")
    
    # Compare with ground truth
    ground_truth = predictions_df[ground_truth_column].tolist()
    
    correct = sum(1 for p, g in zip(predicted_functions, ground_truth) if p == g)
    total = len(predictions_df)
    accuracy = correct / total if total > 0 else 0.0
    
    logger.info(f"Function accuracy: {correct}/{total} = {accuracy:.4f}")
    
    return {
        "function_accuracy": accuracy,
        "correct_predictions": correct,
        "total_predictions": total
    }


def calculate_parameter_accuracy(
    predictions_df: pd.DataFrame,
    response_column: str = "response",
    prediction_column: str = "prediction"
) -> Dict[str, float]:
    """
    Calculate parameter extraction accuracy.
    
    Args:
        predictions_df: DataFrame with predictions
        response_column: Column with ground truth responses (JSON strings)
        prediction_column: Column with predictions
        
    Returns:
        Dictionary with parameter accuracy metrics
    """
    correct_params = 0
    total_with_params = 0
    
    for idx, row in predictions_df.iterrows():
        # Parse ground truth
        try:
            if isinstance(row[response_column], str):
                gt = json.loads(row[response_column])
            else:
                gt = row[response_column]
            
            # Skip if gt is not a dictionary
            if not isinstance(gt, dict):
                continue
                
        except:
            continue
        
        # Get prediction
        pred = row[prediction_column]
        
        # Skip if no parameters expected
        gt_params = gt.get("parameters", {})
        if not gt_params:
            continue
        
        total_with_params += 1
        pred_params = pred.get("parameters", {}) if isinstance(pred, dict) else {}
        
        # Check if all ground truth parameters are correctly predicted
        if all(pred_params.get(k) == v for k, v in gt_params.items()):
            correct_params += 1
    
    param_accuracy = correct_params / total_with_params if total_with_params > 0 else 0.0
    
    logger.info(f"Parameter accuracy: {correct_params}/{total_with_params} = {param_accuracy:.4f}")
    
    return {
        "parameter_accuracy": param_accuracy,
        "correct_parameters": correct_params,
        "total_with_parameters": total_with_params
    }


def calculate_exact_match_accuracy(
    predictions_df: pd.DataFrame,
    response_column: str = "response",
    prediction_column: str = "prediction"
) -> Dict[str, float]:
    """
    Calculate exact match accuracy (function + parameters).
    
    Args:
        predictions_df: DataFrame with predictions
        response_column: Column with ground truth
        prediction_column: Column with predictions
        
    Returns:
        Dictionary with exact match metrics
    """
    exact_matches = 0
    total = len(predictions_df)
    
    for idx, row in predictions_df.iterrows():
        # Parse ground truth
        try:
            if isinstance(row[response_column], str):
                gt = json.loads(row[response_column])
            else:
                gt = row[response_column]
            
            # Skip if gt is not a dictionary
            if not isinstance(gt, dict):
                continue
                
        except:
            continue
        
        pred = row[prediction_column]
        
        # Check exact match
        if isinstance(pred, dict) and isinstance(gt, dict):
            if (pred.get("function_name") == gt.get("function_name") and
                pred.get("parameters") == gt.get("parameters")):
                exact_matches += 1
    
    exact_match_acc = exact_matches / total if total > 0 else 0.0
    
    logger.info(f"Exact match accuracy: {exact_matches}/{total} = {exact_match_acc:.4f}")
    
    return {
        "exact_match_accuracy": exact_match_acc,
        "exact_matches": exact_matches,
        "total": total
    }


def calculate_inference_metrics(predictions_df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate inference performance metrics.
    
    Args:
        predictions_df: DataFrame with predictions and timing metrics
        
    Returns:
        Dictionary with inference metrics
    """
    metrics = {}
    
    if "total_time" in predictions_df.columns:
        metrics["avg_inference_time"] = predictions_df["total_time"].mean()
        metrics["median_inference_time"] = predictions_df["total_time"].median()
    
    if "time_to_first_token" in predictions_df.columns:
        metrics["avg_time_to_first_token"] = predictions_df["time_to_first_token"].mean()
    
    if "tokens_per_second" in predictions_df.columns:
        metrics["avg_tokens_per_second"] = predictions_df["tokens_per_second"].mean()
    
    if "prompt_tokens" in predictions_df.columns:
        metrics["avg_prompt_tokens"] = predictions_df["prompt_tokens"].mean()
    
    if "completion_tokens" in predictions_df.columns:
        metrics["avg_completion_tokens"] = predictions_df["completion_tokens"].mean()
    
    logger.info(f"Calculated {len(metrics)} inference metrics")
    
    return metrics


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    function_specs: Dict[str, Any] = None,
    response_column: str = "response",
    prediction_column: str = "prediction",
    ground_truth_function_column: str = "function_name"
) -> Dict[str, Any]:
    """
    Comprehensive evaluation of predictions.
    
    Args:
        predictions_df: DataFrame with predictions
        function_specs: Function specifications (optional)
        response_column: Column with ground truth responses
        prediction_column: Column with predictions
        ground_truth_function_column: Column with ground truth function names
        
    Returns:
        Dictionary with all evaluation metrics
    """
    logger.info("Running comprehensive evaluation")
    
    metrics = {}
    
    # Function accuracy
    func_metrics = calculate_function_accuracy(
        predictions_df,
        ground_truth_function_column,
        prediction_column
    )
    metrics.update(func_metrics)
    
    # Parameter accuracy
    if response_column in predictions_df.columns:
        param_metrics = calculate_parameter_accuracy(
            predictions_df,
            response_column,
            prediction_column
        )
        metrics.update(param_metrics)
        
        # Exact match
        exact_metrics = calculate_exact_match_accuracy(
            predictions_df,
            response_column,
            prediction_column
        )
        metrics.update(exact_metrics)
    
    # Inference metrics
    inference_metrics = calculate_inference_metrics(predictions_df)
    metrics.update(inference_metrics)
    
    logger.info(f"Evaluation complete. {len(metrics)} metrics calculated")
    
    return metrics


def save_evaluation_metrics(
    metrics: Dict[str, Any],
    output_path: str
) -> str:
    """
    Save evaluation metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics
        output_path: Output file path
        
    Returns:
        Output path
    """
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Saved evaluation metrics to {output_path}")
    
    # Log key metrics
    logger.info("=== Key Metrics ===")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"{key}: {value:.4f}")
        else:
            logger.info(f"{key}: {value}")
    
    return output_path


def create_evaluation_report(
    metrics: Dict[str, Any],
    predictions_df: pd.DataFrame,
    output_dir: str
) -> str:
    """
    Create comprehensive evaluation report.
    
    Args:
        metrics: Evaluation metrics
        predictions_df: Predictions dataframe
        output_dir: Output directory
        
    Returns:
        Path to report
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    report_path = output_path / "evaluation_report.md"
    
    with open(report_path, 'w') as f:
        f.write("# Finetuning Evaluation Report\n\n")
        
        f.write("## Overall Metrics\n\n")
        f.write(f"- **Function Accuracy**: {metrics.get('function_accuracy', 0):.2%}\n")
        f.write(f"- **Parameter Accuracy**: {metrics.get('parameter_accuracy', 0):.2%}\n")
        f.write(f"- **Exact Match Accuracy**: {metrics.get('exact_match_accuracy', 0):.2%}\n")
        f.write(f"- **Total Predictions**: {metrics.get('total_predictions', 0)}\n\n")
        
        f.write("## Inference Performance\n\n")
        f.write(f"- **Avg Inference Time**: {metrics.get('avg_inference_time', 0):.3f}s\n")
        f.write(f"- **Avg Time to First Token**: {metrics.get('avg_time_to_first_token', 0):.3f}s\n")
        f.write(f"- **Avg Tokens/Second**: {metrics.get('avg_tokens_per_second', 0):.2f}\n\n")
        
        f.write("## Dataset Statistics\n\n")
        f.write(f"- **Test Samples**: {len(predictions_df)}\n")
        
        if "function_name" in predictions_df.columns:
            func_counts = predictions_df["function_name"].value_counts()
            f.write(f"- **Unique Functions**: {len(func_counts)}\n")
            f.write("\n### Function Distribution\n\n")
            for func, count in func_counts.items():
                f.write(f"- {func}: {count}\n")
    
    logger.info(f"Created evaluation report: {report_path}")
    return str(report_path)

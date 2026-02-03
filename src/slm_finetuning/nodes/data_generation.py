"""Data generation nodes for creating training datasets."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset


def load_function_specs(function_spec_path: str) -> Dict[str, Any]:
    """
    Load function specifications from JSON file.
    
    Args:
        function_spec_path: Path to function specification JSON file
        
    Returns:
        Dictionary containing function specifications
    """
    with open(function_spec_path, 'r') as f:
        function_specs = json.load(f)
    return {"function_specs": function_specs}


def generate_training_data(
    function_specs: Dict[str, Any],
    num_samples_per_function: int = 100,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic training data from function specifications.
    
    This is a placeholder - in practice, you would use your data generation logic
    from the data_generation notebook or use pre-generated data.
    
    Args:
        function_specs: Function specifications
        num_samples_per_function: Number of training samples per function
        seed: Random seed for reproducibility
        
    Returns:
        DataFrame with generated training data
    """
    # Placeholder - load or generate your training data here
    # For now, we'll assume you have pre-generated data
    
    print(f"Generating training data with {num_samples_per_function} samples per function")
    print(f"Number of functions: {len(function_specs['function_specs'])}")
    
    # In practice, load your existing data or generate new data
    # This should match the structure from your data_generation notebook
    
    return pd.DataFrame({
        "prompt": [],
        "response": [],
        "function_name": []
    })


def load_existing_data(data_path: str) -> pd.DataFrame:
    """
    Load existing training data from CSV or other format.
    
    Args:
        data_path: Path to the data file
        
    Returns:
        DataFrame with training data (cleaned of null values)
    """
    df = pd.read_csv(data_path)
    initial_count = len(df)
    
    # Drop rows with null values in critical columns
    df = df.dropna(subset=['prompt', 'ground_truth'])
    
    dropped = initial_count - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} rows with null values")
    
    print(f"Loaded {len(df)} training samples from {data_path}")
    return df


def split_data(
    data: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        data: Input dataframe
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        seed: Random seed
        
    Returns:
        Dictionary with train, val, and test DataFrames
    """
    from sklearn.model_selection import train_test_split
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, \
        "Ratios must sum to 1.0"
    
    # First split: separate test set
    train_val, test = train_test_split(
        data,
        test_size=test_ratio,
        random_state=seed,
        stratify=data.get('function_name') if 'function_name' in data.columns else None
    )
    
    # Second split: separate train and validation
    val_size = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        random_state=seed,
        stratify=train_val.get('function_name') if 'function_name' in train_val.columns else None
    )
    
    print(f"Data split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
    
    return {
        "train": train,
        "val": val,
        "test": test
    }


def convert_to_hf_dataset(data_splits: Dict[str, pd.DataFrame]) -> Dict[str, Dataset]:
    """
    Convert pandas DataFrames to Hugging Face Datasets.
    
    Args:
        data_splits: Dictionary with train, val, test DataFrames
        
    Returns:
        Dictionary with Hugging Face Dataset objects
    """
    return {
        split_name: Dataset.from_pandas(df.reset_index(drop=True))
        for split_name, df in data_splits.items()
    }

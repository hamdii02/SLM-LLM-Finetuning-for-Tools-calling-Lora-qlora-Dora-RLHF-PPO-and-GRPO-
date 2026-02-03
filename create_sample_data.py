import json
import pandas as pd
from pathlib import Path


def create_sample_training_data():
    """Create sample training data for demonstration."""
    
    # Sample data based on in-car assistant functions
    sample_data = [
        {
            "prompt": "Turn on the radio",
            "response": json.dumps({"function_name": "toggle_radio", "parameters": {"state": "on"}}),
            "function_name": "toggle_radio"
        },
        {
            "prompt": "Turn off the radio",
            "response": json.dumps({"function_name": "toggle_radio", "parameters": {"state": "off"}}),
            "function_name": "toggle_radio"
        },
        {
            "prompt": "Set volume to 50",
            "response": json.dumps({"function_name": "set_volume", "parameters": {"volume_level": 50}}),
            "function_name": "set_volume"
        },
        {
            "prompt": "Increase volume by 10",
            "response": json.dumps({"function_name": "adjust_volume", "parameters": {"volumen_increment": 10}}),
            "function_name": "adjust_volume"
        },
        {
            "prompt": "Turn the volume down by 5",
            "response": json.dumps({"function_name": "adjust_volume", "parameters": {"volumen_increment": -5}}),
            "function_name": "adjust_volume"
        },
        # Add more samples...
        {
            "prompt": "Please turn the radio on",
            "response": json.dumps({"function_name": "toggle_radio", "parameters": {"state": "on"}}),
            "function_name": "toggle_radio"
        },
        {
            "prompt": "Make it louder",
            "response": json.dumps({"function_name": "adjust_volume", "parameters": {"volumen_increment": 10}}),
            "function_name": "adjust_volume"
        },
        {
            "prompt": "Volume to maximum",
            "response": json.dumps({"function_name": "set_volume", "parameters": {"volume_level": 100}}),
            "function_name": "set_volume"
        },
    ]
    
    return pd.DataFrame(sample_data)


def main():
    """Create sample data files if they don't exist."""
    
    # Create Data directory if it doesn't exist
    data_dir = Path("Data")
    data_dir.mkdir(exist_ok=True)
    
    # Check if training data exists
    training_data_path = data_dir / "training_data.csv"
    
    if training_data_path.exists():
        print(f"⚠️  Training data already exists at {training_data_path}")
        response = input("Do you want to overwrite it? (yes/no): ")
        if response.lower() != "yes":
            print("Skipping training data creation.")
            return
    
    # Create sample training data
    print("Creating sample training data...")
    df = create_sample_training_data()
    df.to_csv(training_data_path, index=False)
    print(f"✅ Created training data with {len(df)} samples at {training_data_path}")
    
    # Check function spec
    function_spec_path = data_dir / "function_spec.json"
    if not function_spec_path.exists():
        print(f"\n⚠️  Function spec not found at {function_spec_path}")
        print("Please make sure you have the function_spec.json file in the Data/ directory")
    else:
        print(f"✅ Function spec found at {function_spec_path}")
    
    print("\n" + "="*60)
    print("Sample Data Created!")
    print("="*60)
    print("\n⚠️  NOTE: This is minimal sample data for testing.")
    print("For real training, you need:")
    print("  1. More samples (100+ per function)")
    print("  2. Diverse phrasings")
    print("  3. Edge cases")
    print("\nYou can now run the pipeline with:")
    print("  python quickstart.py --full")


if __name__ == "__main__":
    main()

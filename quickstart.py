#!/usr/bin/env python3
"""
Quick start script to run the full finetuning pipeline.
This script provides an easy way to run different pipeline configurations.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str]):
    """Run a command and handle errors."""
    print(f"\n🚀 Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n❌ Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run SLM Finetuning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline (data prep, training, inference, evaluation)
  python quickstart.py --full
  
  # Run training only (with LoRA)
  python quickstart.py --training
  
  # Run training with QLoRA (4-bit quantization)
  python quickstart.py --training --qlora
  
  # Run training with DoRA (Weight-Decomposed LoRA)
  python quickstart.py --training --dora
  
  # Run inference only (assumes model exists)
  python quickstart.py --inference
  
  # Run evaluation only
  python quickstart.py --evaluation
  
  # Dry run (just show what would be executed)
  python quickstart.py --full --dry-run
        """
    )
    
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full end-to-end pipeline"
    )
    parser.add_argument(
        "--training",
        action="store_true",
        help="Run training pipeline only"
    )
    parser.add_argument(
        "--inference",
        action="store_true",
        help="Run inference pipeline only"
    )
    parser.add_argument(
        "--evaluation",
        action="store_true",
        help="Run evaluation only (via tags)"
    )
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="Enable QLoRA (4-bit quantization)"
    )
    parser.add_argument(
        "--dora",
        action="store_true",
        help="Enable DoRA (Weight-Decomposed LoRA)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show commands without executing"
    )
    parser.add_argument(
        "--kedro-args",
        nargs=argparse.REMAINDER,
        help="Additional arguments to pass to kedro"
    )
    
    args = parser.parse_args()
    
    # Check if kedro is installed
    try:
        subprocess.run(["kedro", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kedro not found. Please install dependencies:")
        print("   uv sync")
        print("   OR")
        print("   pip install -e .")
        sys.exit(1)
    
    # Build kedro command
    kedro_cmd = ["kedro", "run"]
    
    # Determine pipeline
    if args.training:
        kedro_cmd.extend(["--pipeline", "training"])
    elif args.inference:
        kedro_cmd.extend(["--pipeline", "inference"])
    elif args.evaluation:
        kedro_cmd.extend(["--tags", "evaluation"])
    elif args.full or not any([args.training, args.inference, args.evaluation]):
        # Default to full pipeline
        kedro_cmd.extend(["--pipeline", "full"])
    
    # Add environment-specific configuration
    if args.qlora:
        print("✨ Enabling QLoRA (4-bit quantization)")
        kedro_cmd.extend(["--env", "qlora"])
    elif args.dora:
        print("✨ Enabling DoRA (Weight-Decomposed LoRA)")
        kedro_cmd.extend(["--env", "dora"])
    
    # Add any additional kedro arguments
    if args.kedro_args:
        kedro_cmd.extend(args.kedro_args)
    
    # Show info
    print("=" * 60)
    print("SLM Finetuning Pipeline")
    print("=" * 60)
    
    if args.full:
        print("📋 Mode: Full End-to-End Pipeline")
        print("   - Data preparation")
        adapter_type = "DoRA" if args.dora else ("QLoRA" if args.qlora else "LoRA")
        print(f"   - Model setup with {adapter_type}")
        print("   - Training")
        print("   - Inference")
        print("   - Evaluation")
    elif args.training:
        print("📋 Mode: Training Only")
        print("   - Data preparation")
        adapter_type = "DoRA" if args.dora else ("QLoRA" if args.qlora else "LoRA")
        print(f"   - Model setup with {adapter_type}")
        print("   - Training")
    elif args.inference:
        print("📋 Mode: Inference Only")
        print("   - Load trained model")
        print("   - Generate predictions")
        print("   - Evaluate results")
    elif args.evaluation:
        print("📋 Mode: Evaluation Only")
    
    print(f"\n🔧 Command: {' '.join(kedro_cmd)}")
    print("=" * 60)
    
    if args.dry_run:
        print("\n✅ Dry run complete. Use without --dry-run to execute.")
        return
    
    # Run the pipeline
    run_command(kedro_cmd)
    
    print("\n" + "=" * 60)
    print("✅ Pipeline completed successfully!")
    print("=" * 60)
    print("\n📊 Check outputs:")
    print("   - Model: models/fine_tuned_adapter/")
    print("   - Predictions: evaluation/predictions.csv")
    print("   - Metrics: evaluation/metrics.json")
    print("   - Report: evaluation/evaluation_report.md")


if __name__ == "__main__":
    main()

"""Main CLI entry point for Kedro pipeline."""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from kedro.framework.cli.cli import main as kedro_main

if __name__ == "__main__":
    kedro_main()

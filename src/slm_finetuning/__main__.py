"""Kedro project package."""

__version__ = "0.1.0"

# Ensure proper imports
from pathlib import Path
import sys

# Add src to path if needed
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

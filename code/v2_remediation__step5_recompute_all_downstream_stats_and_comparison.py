"""Compatibility entry point for the current harmonized downstream analysis."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("recompute_harmonized_clinical.py")), run_name="__main__")

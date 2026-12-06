"""Shared default paths for the repository's runnable commands."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "dataset"
FIGURES_DIR = PROJECT_DIR / "figures"

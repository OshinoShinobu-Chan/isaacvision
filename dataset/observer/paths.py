"""Paths and shared constants for the observer tooling package."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATASET_DIR = PACKAGE_DIR.parent
ROOT = DATASET_DIR.parent
MOD_DIR = DATASET_DIR / "observer_mod"

LOG_MARKER = "IVOBS|"
ERR_MARKER = "IVOBS_ERR|"

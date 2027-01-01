"""Locations of shipped Gym resources and repository-level tools."""

from pathlib import Path

GYM_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = GYM_ROOT.parents[1]
MOD_DIR = GYM_ROOT / "mod"
WINE_WRAPPER = PROJECT_ROOT / "tools/wine-arm64"

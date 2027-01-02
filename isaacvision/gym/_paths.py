"""Locations of shipped Gym resources and repository-level tools."""

from pathlib import Path

from isaacvision.config.loader import PROJECT_ROOT

GYM_ROOT = Path(__file__).resolve().parent
MOD_DIR = GYM_ROOT / "mod"
WINE_WRAPPER = PROJECT_ROOT / "tools/wine-arm64"

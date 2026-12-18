"""Paths and shared constants for the controller tooling package."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATASET_DIR = PACKAGE_DIR.parent
ROOT = DATASET_DIR.parent
MOD_DIR = DATASET_DIR / "controller_mod"
CAPABILITIES_PATH = PACKAGE_DIR / "capabilities.json"
DEFAULT_LOG_DIR = ROOT / "runs" / "dataset" / "controller"
DEFAULT_MODS_DIR = ROOT / "runs" / "game" / "mods"
CONTROLLER_MOD_NAME = "controller_mod"
BRIDGE_DIR_NAME = "bridge"


def instance_dir(instance: str) -> Path:
    return ROOT / "runs" / "instances" / instance


def instance_mods_dir(instance: str) -> Path:
    return instance_dir(instance) / "game" / "mods"


def default_command_log_path(instance: str) -> Path:
    return DEFAULT_LOG_DIR / f"{instance}_command_log.json"

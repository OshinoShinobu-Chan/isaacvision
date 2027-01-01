"""Public Gym imports and the dependency-free setup tools."""

import subprocess
import sys
from pathlib import Path


def test_gym_exports_the_existing_environment_api():
    from isaacvision.gym import IsaacEnv, env, open_game

    assert IsaacEnv is env.IsaacEnv
    assert open_game is env.open_game


def test_setup_tools_work_without_site_packages_from_another_directory(tmp_path):
    root = Path(__file__).resolve().parents[2]
    probe = """
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from isaacvision.gym.admission.import_save import import_save
from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from tools.build_luasocket import _load_project_config

assert callable(import_save)
assert DEFAULT_CONFIG == root / "isaacvision.toml"
assert _load_project_config(DEFAULT_CONFIG) == load_config(DEFAULT_CONFIG)
"""
    subprocess.run(
        [sys.executable, "-ISB", "-c", probe, str(root)], cwd=tmp_path, timeout=10, check=True
    )

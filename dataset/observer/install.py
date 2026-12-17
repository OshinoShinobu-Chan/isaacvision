"""Installation helper for the observer mod."""

from __future__ import annotations

import shutil
from pathlib import Path

from .paths import MOD_DIR


def install_observer(mods_dir: Path) -> Path:
    """Copy observer_mod into a game/instance mods directory."""
    mods_dir = Path(mods_dir)
    mods_dir.mkdir(parents=True, exist_ok=True)
    dst = mods_dir / "observer_mod"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(MOD_DIR, dst)
    return dst

"""Resolve the same Wine binaries for launching and checking action receipts."""

import shutil
from pathlib import Path

from .settings import Config


def wine_commands(config: Config) -> tuple[str, list[str]]:
    """Select the launcher and its matching server or the wrapper's server mode."""
    paths = config.paths
    binary = shutil.which(paths.wine)
    if binary is None:
        raise FileNotFoundError(f"missing Wine launcher: {paths.wine}")
    binary = str(Path(binary).absolute())
    if paths.wineserver is not None:
        server = shutil.which(paths.wineserver)
        if server is None:
            raise FileNotFoundError(f"missing wineserver: {paths.wineserver}")
        return binary, [str(Path(server).absolute())]
    server = Path(binary).with_name("wineserver")
    return binary, [str(server)] if server.is_file() else [binary, "--wineserver"]

"""IsaacVision observer mod tooling (step 1).

Submodules:
- ``paths``: shared paths/constants
- ``install``: install observer_mod into a mods directory
- ``transport``: collect/reassemble chunked IVOBS log snapshots
- ``validation``: snapshot schema/field validation and file loading
- ``align``: screenshot-to-snapshot alignment
- ``replay``: snapshot timeline replay/consistency checks
- ``cli``: command line interface
"""

from .align import align_snapshot, png_dimensions
from .cli import main
from .install import install_observer
from .paths import ERR_MARKER, LOG_MARKER, MOD_DIR, ROOT
from .replay import replay_records
from .transport import (
    ChunkAssembler,
    ChunkGroup,
    checksum32,
    collect_log,
    resolve_log_path,
    snapshot_filename,
)
from .validation import load_snapshot_files, validate_snapshot

__all__ = [
    "MOD_DIR",
    "ROOT",
    "LOG_MARKER",
    "ERR_MARKER",
    "install_observer",
    "checksum32",
    "ChunkGroup",
    "ChunkAssembler",
    "resolve_log_path",
    "snapshot_filename",
    "collect_log",
    "validate_snapshot",
    "load_snapshot_files",
    "png_dimensions",
    "align_snapshot",
    "replay_records",
    "main",
]

"""Shared file checks for installation, repair and the recording worker."""

import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    """Return an uppercase digest without reading a whole binary into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest().upper()


def is_reparse(path: Path) -> bool:
    """Reject symlinks, junctions and other Windows reparse points."""
    try:
        return bool(path.lstat().st_file_attributes & 0x400)
    except FileNotFoundError:
        return False


def file_id(path: Path) -> str | None:
    """Identify a single-link ordinary file for a later ownership check."""
    if not path.is_file() or is_reparse(path):
        return None
    info = path.stat()
    return f"{info.st_dev}:{info.st_ino}" if info.st_ino and info.st_nlink == 1 else None

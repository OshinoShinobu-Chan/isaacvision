"""Publish complete, verified directories on the same filesystem."""

import errno
import os
import sys
from pathlib import Path


def _linux_rename(staged: Path, destination: Path) -> bool:
    import ctypes

    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        return False
    at_fdcwd, no_replace = -100, 1
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if not rename(at_fdcwd, os.fsencode(staged), at_fdcwd, os.fsencode(destination), no_replace):
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
        return False
    raise OSError(error, os.strerror(error), destination)


def publish_directory(staged: Path, destination: Path) -> None:
    """Install a staged directory in a trusted parent without claiming an existing name."""
    if os.name == "nt":  # Windows rename already rejects an existing target.
        staged.rename(destination)
        return
    if sys.platform == "linux" and _linux_rename(staged, destination):
        return
    # Some ZFS versions lack RENAME_NOREPLACE. Reserve the name exclusively
    # before rename. Only the owner of this empty directory can publish to it.
    destination.mkdir(mode=0o700)
    reservation = destination.lstat()
    try:
        staged.rename(destination)
    except OSError:
        try:
            if os.path.samestat(reservation, destination.lstat()):
                destination.rmdir()
        except FileNotFoundError:
            pass
        raise

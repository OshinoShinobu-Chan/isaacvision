"""Build an independent, transparent-resource-only hidden minimap mod."""

from __future__ import annotations

import argparse
import ctypes
import errno
import os
import shutil
import stat
import sys
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

from ..config.settings import check_private_path

_RESOURCES = {
    "minimap1.png": (128, 256),
    "minimap2.png": (256, 256),
    "minimap_icons.png": (128, 160),
    "minimap_questionmark.png": (32, 32),
}
_METADATA = Path(__file__).with_name("metadata.xml")
_RENAME_NOREPLACE = 1


def _reject_symlink_components(path: Path) -> None:
    """Reject symlinks in the requested path to avoid ambiguous destinations."""
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError(f"symlink path component is not allowed: {component}")


def _publish_noreplace(staging: Path, requested: Path, parent_fd: int) -> None:
    """Atomically publish sibling directory names without replacing a target."""
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise OSError(errno.ENOSYS, "atomic no-replace publication is unavailable") from exc
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        parent_fd,
        os.fsencode(staging.name),
        parent_fd,
        os.fsencode(requested.name),
        _RENAME_NOREPLACE,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise OSError(error_number, "atomic no-replace publication is unsupported")
        raise OSError(error_number, os.strerror(error_number), str(requested))


def _open_directory_chain(path: Path) -> int:
    """Open every path component without following links."""
    directory_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in path.parts[1:]:
            next_fd = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            os.close(directory_fd)
            directory_fd = next_fd
        return directory_fd
    except BaseException:
        os.close(directory_fd)
        raise


def _same_inode(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _cleanup_staging(
    parent_fd: int,
    staging_name: str,
    staging_identity: os.stat_result,
    directories: list[tuple[int, str, os.stat_result]],
    files: list[tuple[int, str, os.stat_result]],
) -> None:
    """Remove only builder-created files from the still-identical staging directory."""
    try:
        entry = os.stat(staging_name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        return
    if not _same_inode(entry, staging_identity):
        return
    for directory_fd, name, identity in files:
        try:
            entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if _same_inode(entry, identity):
                os.unlink(name, dir_fd=directory_fd)
        except OSError:
            pass
    for directory_fd, name, identity in reversed(directories):
        try:
            entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if _same_inode(entry, identity) and stat.S_ISDIR(entry.st_mode):
                os.rmdir(name, dir_fd=directory_fd)
        except OSError:
            pass
    try:
        entry = os.stat(staging_name, dir_fd=parent_fd, follow_symlinks=False)
        if _same_inode(entry, staging_identity):
            os.rmdir(staging_name, dir_fd=parent_fd)
    except OSError:
        pass


def build_mod(destination: Path) -> Path:
    """Atomically create a standalone hidden-minimap mod at ``destination``.

    The destination's parent must exist and the destination itself must be absent.
    The published tree contains only metadata and four transparent replacement textures.

    Args:
        destination: New mod root directory, not a parent into which a folder is added.

    Returns:
        The absolute path to the newly published mod root.

    Raises:
        FileExistsError: If the destination already exists.
        ValueError: If the path contains a symlink or is a private-data location.
        FileNotFoundError: If the destination's parent does not exist.
        OSError: If safe atomic publication is unavailable or a filesystem operation fails.
    """
    requested = Path(destination).expanduser()
    if not requested.is_absolute():
        requested = Path.cwd() / requested
    if ".." in requested.parts:
        raise ValueError("destination path must not contain '..'")
    requested = Path(os.path.abspath(requested))
    check_private_path(requested)
    _reject_symlink_components(requested)
    parent = requested.parent
    parent_fd = _open_directory_chain(parent)
    staging_name: str | None = None
    staging_identity: os.stat_result | None = None
    directories: list[tuple[int, str, os.stat_result]] = []
    files: list[tuple[int, str, os.stat_result]] = []
    stack = ExitStack()
    stack.callback(os.close, parent_fd)
    try:
        try:
            os.stat(requested.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(f"destination already exists: {requested}")
        staging_name = f".{requested.name}.build-{os.urandom(12).hex()}"
        os.mkdir(staging_name, mode=0o700, dir_fd=parent_fd)
        staging_identity = os.stat(staging_name, dir_fd=parent_fd, follow_symlinks=False)
        staging_fd = os.open(
            staging_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd
        )
        stack.callback(os.close, staging_fd)
        if not _same_inode(os.fstat(staging_fd), staging_identity):
            raise OSError(errno.ESTALE, "staging directory changed during creation")

        def open_child(parent_dir_fd: int, name: str) -> int:
            os.mkdir(name, dir_fd=parent_dir_fd)
            identity = os.stat(name, dir_fd=parent_dir_fd, follow_symlinks=False)
            directories.append((parent_dir_fd, name, identity))
            child_fd = os.open(
                name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=parent_dir_fd,
            )
            stack.callback(os.close, child_fd)
            if not _same_inode(os.fstat(child_fd), identity):
                raise OSError(errno.ESTALE, f"{name} directory changed during creation")
            return child_fd

        with _METADATA.open("rb") as source:
            metadata_fd = os.open(
                "metadata.xml",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=staging_fd,
            )
            metadata_identity = os.fstat(metadata_fd)
            files.append((staging_fd, "metadata.xml", metadata_identity))
            with os.fdopen(metadata_fd, "wb") as target:
                shutil.copyfileobj(source, target)
        resources_fd = open_child(staging_fd, "resources")
        gfx_fd = open_child(resources_fd, "gfx")
        ui_fd = open_child(gfx_fd, "ui")
        for name, size in _RESOURCES.items():
            resource_fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=ui_fd,
            )
            identity = os.fstat(resource_fd)
            files.append((ui_fd, name, identity))
            with os.fdopen(resource_fd, "wb") as target:
                with Image.new("RGBA", size, (0, 0, 0, 0)) as blank:
                    blank.save(target, format="PNG")
        if set(os.listdir(ui_fd)) != set(_RESOURCES):
            raise OSError(errno.ESTALE, "resource directory contents changed during build")
        if set(os.listdir(resources_fd)) != {"gfx"} or set(os.listdir(gfx_fd)) != {"ui"}:
            raise OSError(errno.ESTALE, "resource subdirectory contents changed during build")
        for parent_dir_fd, name, identity in directories:
            entry = os.stat(name, dir_fd=parent_dir_fd, follow_symlinks=False)
            if not stat.S_ISDIR(entry.st_mode) or not _same_inode(entry, identity):
                raise OSError(errno.ESTALE, f"directory changed during build: {name}")
        if set(os.listdir(staging_fd)) != {"metadata.xml", "resources"}:
            raise OSError(errno.ESTALE, "staging contents changed during build")
        for parent_dir_fd, name, identity in files:
            entry = os.stat(name, dir_fd=parent_dir_fd, follow_symlinks=False)
            if not stat.S_ISREG(entry.st_mode) or not _same_inode(entry, identity):
                raise OSError(errno.ESTALE, f"file changed during build: {name}")
        if not _same_inode(os.fstat(parent_fd), os.stat(parent, follow_symlinks=False)):
            raise OSError(errno.ESTALE, "destination parent changed during build")
        staging_entry = os.stat(staging_name, dir_fd=parent_fd, follow_symlinks=False)
        if not _same_inode(staging_entry, staging_identity):
            raise OSError(errno.ESTALE, "staging directory changed during build")
        _publish_noreplace(Path(staging_name), requested, parent_fd)
        staging_name = None
        return requested
    finally:
        try:
            if staging_name is not None and staging_identity is not None:
                _cleanup_staging(parent_fd, staging_name, staging_identity, directories, files)
        finally:
            stack.close()


def main() -> None:
    """Run the standalone mod builder command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new, absent mod root directory")
    args = parser.parse_args()
    try:
        print(build_mod(args.output))
    except (OSError, ValueError) as exc:
        print(f"minimap build failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()

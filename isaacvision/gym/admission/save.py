"""Check and isolate local J835 saves. The game verifies the native checksum."""

import hashlib
import os
import re
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path
from struct import Struct

from ..config.settings import check_private_path

_HEADER = b"ISAACNGSAVE09R  "
_MAX_BYTES = 4 * 1024 * 1024  # Bound reads even though the bestiary has variable size.
_MAX_LOG_BYTES = 16 * 1024 * 1024
_SLOT = "persistentgamedata1.dat"  # Local storage branch of FUN_008b4500.
_CHUNK = Struct("<III")
_PAIR = Struct("<II")

# Order, counts and actual widths written by FUN_008836a0 and read by FUN_00881ee0.
# Except for achievements, fixed chunks declare four bytes per record even for flags.
_FIXED = (
    (638, 1),
    (496, 4),
    (14, 4),
    (733, 1),
    (7, 1),
    (104, 1),
    (46, 1),
    (27, 4),
    (2, 4),
    (80, 1),
)


def _parse_save(data: bytes) -> tuple[int, int]:
    """Verify the chunks and unlock flags and return the two menu settings from chunk 9."""
    if type(data) is not bytes or len(data) > _MAX_BYTES or not data.startswith(_HEADER):
        raise ValueError("invalid J835 save header or size")

    pos = len(_HEADER) + 4  # Skip the separate field after the header.
    end = len(data) - 8  # Exclude the save counter and native checksum.

    def take(size: int) -> int:
        nonlocal pos
        start = pos
        if size > end - start:
            raise ValueError("truncated J835 save")
        pos += size
        return start

    for tag, (count, width) in enumerate(_FIXED, 1):
        header = _CHUNK.unpack_from(data, take(_CHUNK.size))
        declared = count if tag == 1 else count * 4
        if header != (tag, declared, count):
            raise ValueError(f"invalid J835 chunk {tag}")
        start = take(count * width)
        if width == 1 and max(data[start:pos]) > 1:
            raise ValueError(f"invalid boolean in J835 chunk {tag}")
        if tag == 1:
            # Index 0 is reserved. Require the exact unlock flag for IDs 1 through 637.
            for index in range(1, count):
                if data[start + index] != 1:
                    raise ValueError(f"locked achievement {index}")
        elif tag == 9:
            settings = _PAIR.unpack_from(data, start)

    # The final bestiary chunk counts only one uint32 per key-value pair in its length.
    tag, total, tables = _CHUNK.unpack_from(data, take(_CHUNK.size))
    if tag != 11 or tables != 4 or not total:
        raise ValueError("invalid J835 bestiary header")
    for expected in (4, 2, 3, 1):
        key, size = _PAIR.unpack_from(data, take(_PAIR.size))
        if key != expected or size % 4 or size > total:
            raise ValueError("invalid J835 bestiary table")
        take(2 * size)
        total -= size
    if total or pos != end:
        raise ValueError("inconsistent J835 bestiary or trailing data")
    return settings


def validate_unlocks(data: bytes) -> None:
    """Check the J835 layout and unlock flags, leaving checksum and load checks to the game."""
    _parse_save(data)


def menu_difficulty(data: bytes) -> int:
    """Return the regular character page's menu difficulty (0 normal, 1 hard) before a run."""
    # FUN_008a3f30 uses the two settings read by FUN_00881ee0 as difficulty and page.
    difficulty, page = _parse_save(data)
    if page != 0 or difficulty not in (0, 1):
        raise ValueError("unsupported J835 menu page or difficulty")
    return difficulty


@contextmanager
def _directory(path: Path):
    """Pin each directory by descriptor, rejecting symlinks and parent traversal."""
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[1:] if path.anchor else path.parts:
            if part == "..":
                raise ValueError("parent traversal in save path")
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_file(path: Path, *, limit: int, forbidden: int, stable: bool = True) -> bytes:
    """Pin the file and read length. Only startup logs may be empty or grow during a read."""

    def check(info: os.stat_result) -> None:
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_nlink != 1
            or info.st_mode & forbidden
            or not 0 <= info.st_size <= limit
            or (stable and info.st_size == 0)
        ):
            raise ValueError(f"unsafe file permissions, ownership, type or size: {path}")

    with _directory(path.parent) as parent:
        entry = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        check(entry)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
        fd = os.open(path.name, flags, dir_fd=parent)
        try:
            before = os.fstat(fd)
            check(before)
            if not os.path.samestat(entry, before):
                raise ValueError("file replaced while opening")
            data = os.pread(fd, before.st_size, 0)
            after = os.fstat(fd)
            check(after)
            current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not os.path.samestat(current, after):
                raise ValueError("file replaced while reading")
            if len(data) != before.st_size or after.st_size < before.st_size:
                raise ValueError("short read or truncated file")
            if stable and (
                before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns
            ):
                raise ValueError("file changed while reading")
            return data
        finally:
            os.close(fd)


def read_baseline(path: Path, expected_sha256: str) -> bytes:
    """Require all write bits clear and verify the lowercase SHA-256 and every unlock."""
    if not isinstance(expected_sha256, str) or not re.fullmatch("[0-9a-f]{64}", expected_sha256):
        raise ValueError("invalid baseline SHA-256")
    check_private_path(path)
    data = _read_file(path, limit=_MAX_BYTES, forbidden=0o222)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("baseline SHA-256 mismatch")
    validate_unlocks(data)
    return data


def read_replica(path: Path) -> bytes:
    """Verify the replica layout and unlocks and reject non-owner write permissions."""
    data = _read_file(path, limit=_MAX_BYTES, forbidden=0o022)
    validate_unlocks(data)
    return data


def read_log(path: Path, *, stable: bool = True) -> bytes:
    """Read up to 16 MiB of a possibly group-writable log. Require stability after startup."""
    if type(stable) is not bool:
        raise ValueError("stable must be a boolean")
    return _read_file(path, limit=_MAX_LOG_BYTES, forbidden=0o002, stable=stable)


def stage_baseline(data: bytes, directory: Path) -> Path:
    """Publish a writable slot 1 copy in the caller's private directory without overwriting."""
    validate_unlocks(data)
    with _directory(directory) as parent:
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or info.st_mode & stat.S_IWOTH:
            raise ValueError("unsafe staging directory")
        name = f".{_SLOT}.{secrets.token_hex(16)}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=parent)
        try:
            try:
                if os.write(fd, data) != len(data):
                    raise OSError("incomplete baseline copy")
                os.fsync(fd)
            finally:
                os.close(fd)
            os.link(name, _SLOT, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.unlink(name, dir_fd=parent)
    return directory / _SLOT

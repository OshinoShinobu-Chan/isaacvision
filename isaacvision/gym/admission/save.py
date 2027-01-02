"""Check and isolate local J835 saves. The game verifies the native checksum."""

import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from struct import Struct

from isaacvision.config.paths import nonprivate_path

_HEADER = b"ISAACNGSAVE09R  "
_MAX_BYTES = 4 * 1024 * 1024  # Bound reads even though the bestiary has variable size.
_MAX_LOG_BYTES = 16 * 1024 * 1024
_SLOT = "persistentgamedata1.dat"  # Local storage branch of FUN_008b4500.
_CHUNK = Struct("<III")
_PAIR = Struct("<II")
PinnedSave = tuple[Callable[[Path], tuple[Path, os.stat_result]], int, str]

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
    if not data.startswith(_HEADER):
        raise ValueError("invalid J835 save header")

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
def _directory(path: Path) -> Generator[int]:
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


def _read_file(
    path: Path, *, limit: int, forbidden: int, stable: bool = True
) -> tuple[bytes, os.stat_result]:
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
            # Look up the original path again: the pinned parent may have moved.
            if not os.path.samestat(path.lstat(), after):
                raise ValueError("file replaced while reading")
            if len(data) != before.st_size or after.st_size < before.st_size:
                raise ValueError("short read or truncated file")
            if stable and (
                before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns
            ):
                raise ValueError("file changed while reading")
            return data, after
        finally:
            os.close(fd)


def _baseline(path: Path) -> tuple[bytes, os.stat_result]:
    return _read_file(nonprivate_path(path), limit=_MAX_BYTES, forbidden=0o222)


def baseline_digest(path: Path) -> str:
    """Recheck the bounded read-only file after a session without parsing it again."""
    return hashlib.sha256(_baseline(path)[0]).hexdigest()


def _read_baseline(path: Path, expected_sha256: str) -> tuple[bytes, os.stat_result]:
    data, info = _baseline(path)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("baseline SHA-256 mismatch")
    return data, info


def read_baseline(path: Path, expected_sha256: str) -> bytes:
    """Require all write bits clear and verify the lowercase SHA-256 and every unlock."""
    data, _ = _read_baseline(path, expected_sha256)
    validate_unlocks(data)
    return data


@contextmanager
def pinned_baseline(path: Path, expected: str | None) -> Generator[PinnedSave]:
    """Provide a replica writer, menu difficulty and digest for one pinned baseline."""
    if expected is None:
        raise ValueError("set admission.baseline_sha256 to the digest printed by import_save")
    data, original = _read_baseline(path, expected)
    difficulty = menu_difficulty(data)  # Also checks the layout and all unlock flags.

    def stage(directory: Path) -> tuple[Path, os.stat_result]:
        replica = stage_baseline(data, directory)
        return replica, confirm_replica(replica, data)

    try:
        yield stage, difficulty, expected
    finally:
        # The same digest binds the already parsed contents. Detect a same-byte replacement too.
        _, current = _read_baseline(path, expected)
        if not os.path.samestat(current, original) or original.st_ctime_ns != current.st_ctime_ns:
            raise ValueError("the admission baseline changed during this session")


def _read_replica(path: Path) -> tuple[bytes, os.stat_result]:
    return _read_file(path, limit=_MAX_BYTES, forbidden=0o022)


def confirm_replica(path: Path, baseline: bytes) -> os.stat_result:
    """Bind the private slot's identity to an exact copy of the admitted bytes."""
    data, info = _read_replica(path)
    if data != baseline:
        raise ValueError("the isolated slot does not match its admission baseline")
    return info


def read_replica(path: Path) -> bytes:
    """Verify the replica layout and unlocks and reject non-owner write permissions."""
    data, _ = _read_replica(path)
    validate_unlocks(data)
    return data


def read_replica_with_difficulty(path: Path) -> tuple[bytes, int]:
    """Read the current replica and validate its unlocks and menu settings in one pass."""
    data, _ = _read_replica(path)
    return data, menu_difficulty(data)


def read_log(path: Path, *, stable: bool = True) -> bytes:
    """Read up to 16 MiB of a possibly group-writable log. Require stability after startup."""
    data, _ = _read_file(path, limit=_MAX_LOG_BYTES, forbidden=0o002, stable=stable)
    return data


def stage_baseline(data: bytes, directory: Path) -> Path:
    """Publish the admitted bytes to a new writable slot 1 in a private directory."""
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

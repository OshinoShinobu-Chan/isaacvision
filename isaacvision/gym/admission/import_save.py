"""Import a user-supplied J835 save as an independent, read-only baseline."""

import argparse
import errno
import hashlib
import os
import stat
import zlib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from struct import Struct
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from isaacvision.config.paths import resolve_nonprivate_path

from ..config import Config, load_config
from .save import _MAX_BYTES, _SLOT, _baseline, _directory, menu_difficulty

_ZIP_LIMIT = 8 * 1024 * 1024
_CENTRAL_LIMIT = 128 * 1024
_ENTRY_LIMIT = 256
_EXPANDED_LIMIT = 16 * 1024 * 1024
_RATIO_LIMIT = 200
_CHUNK = 64 * 1024
_END = Struct("<4s4H2IH")
_LOCAL = Struct("<4s5H3I2H")
_EXTRA = Struct("<HH")
_SLOT_NAMES = {_SLOT, f"rep_{_SLOT}"}


def _check_paths(source: Path, target: Path, game_dir: Path) -> None:
    game = game_dir.resolve()
    for path in (source, target):
        if path.anchor != "/" or not path.name or ".." in path.parts:
            raise ValueError("the input and baseline must be unambiguous absolute file paths")
        if path.is_relative_to(game_dir) or resolve_nonprivate_path(path).is_relative_to(game):
            raise ValueError("the input and baseline must be outside the game installation")
    if source == target:
        raise ValueError("the input and baseline must be separate files")


def _unchanged(first: os.stat_result, last: os.stat_result) -> bool:
    return (
        os.path.samestat(first, last)
        and first.st_mtime_ns == last.st_mtime_ns
        and first.st_ctime_ns == last.st_ctime_ns
        and first.st_size == last.st_size
    )


@contextmanager
def _open_source(path: Path, limit: int) -> Generator[tuple[BinaryIO, int]]:
    with _directory(path.parent) as parent:
        entry = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if (
            not stat.S_ISREG(entry.st_mode)
            or entry.st_uid != os.geteuid()
            or entry.st_nlink != 1
            or not 0 < entry.st_size <= limit
        ):
            raise ValueError(
                "input must be an owned regular file with one link, within the size limit"
            )

        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_NOATIME
        with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb", buffering=0) as stream:
            if not _unchanged(entry, os.fstat(stream.fileno())):
                raise ValueError("input changed while opening")
            yield stream, entry.st_size
            current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not _unchanged(entry, current):
                raise ValueError("input changed while reading")


def _central_directory(stream: BinaryIO, size: int) -> tuple[int, int]:
    # Bound the metadata before ZipFile allocates entries. Only ordinary single-part ZIPs fit.
    start = max(0, size - _END.size)
    stream.seek(start)
    tail = stream.read(size - start)
    if not (tail.startswith(b"PK\x05\x06") and tail.endswith(b"\0\0")):
        start = max(0, size - 65535 - _END.size)
        stream.seek(start)
        tail = stream.read(size - start)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0 or len(tail) - end < _END.size:
        raise ValueError("missing ZIP end record")
    _, disk, central_disk, local_count, count, length, offset, comment = _END.unpack_from(tail, end)
    if (
        disk
        or central_disk
        or local_count != count
        or not 0 < count <= _ENTRY_LIMIT
        or not 0 < length <= _CENTRAL_LIMIT
        or offset + length != start + end
        or end + _END.size + comment != len(tail)
    ):
        raise ValueError(
            "invalid or oversized ZIP directory; split or ZIP64 archives are unsupported"
        )
    if start + end >= 20:
        stream.seek(start + end - 20)
        if stream.read(4) == b"PK\x06\x07":
            raise ValueError("ZIP64 archives are unsupported")
    return count, offset


def _check_extra(extra: bytes) -> None:
    offset = 0
    while offset < len(extra):
        if len(extra) - offset < _EXTRA.size:
            raise ValueError("invalid ZIP extra field")
        kind, length = _EXTRA.unpack_from(extra, offset)
        offset += _EXTRA.size + length
        if offset > len(extra) or kind in {0x0001, 0x000D, 0x756E}:
            raise ValueError("invalid or unsupported ZIP extra field (ZIP64 or Unix link metadata)")


def _member_path(member: ZipInfo) -> tuple[str, ...]:
    name = member.orig_filename
    if len(name) > 1024 or name.count("/") > 32:
        raise ValueError("ZIP member path exceeds length or nesting limits")
    parts = tuple(name.removesuffix("/").casefold().split("/"))
    if (
        member.filename != name
        or "\\" in name
        or ":" in name
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
        or any(not part or part != part.strip() or part.endswith(".") for part in parts)
    ):
        raise ValueError("unsafe ZIP member name")
    directory = name.endswith("/")
    mode = stat.S_IFMT(member.external_attr >> 16)
    if (
        mode not in {0, stat.S_IFDIR if directory else stat.S_IFREG}
        or member.external_attr & 0x448  # DOS volume, device, and Windows reparse point
        or (not directory and member.external_attr & 0x10)
        or (directory and member.file_size)
    ):
        raise ValueError("ZIP contains a link or special file")
    return parts


def _read_zip(stream: BinaryIO, size: int) -> bytes:
    count, central_offset = _central_directory(stream, size)
    with ZipFile(stream) as archive:
        members = archive.infolist()
        if len(members) != count:
            raise ValueError("inconsistent ZIP member count")
        paths = {}
        slots = []
        total = 0
        end = central_offset
        for member in sorted(members, key=lambda item: item.header_offset, reverse=True):
            parts = _member_path(member)
            if parts in paths:
                raise ValueError("duplicate ZIP member name")
            paths[parts] = directory = member.is_dir()
            _check_extra(member.extra)
            if member.compress_type not in {ZIP_STORED, ZIP_DEFLATED} or member.flag_bits & ~0x080E:
                raise ValueError("unsupported ZIP compression, encryption or flags")
            total += member.file_size
            if (
                not 0 <= member.header_offset <= end - _LOCAL.size - member.compress_size
                or member.file_size > _MAX_BYTES
                or member.file_size > _RATIO_LIMIT * member.compress_size
                or total > _EXPANDED_LIMIT
                or (member.compress_type == ZIP_STORED and member.file_size != member.compress_size)
            ):
                raise ValueError("ZIP members overlap or exceed size or expansion limits")
            if not directory and parts[-1] in _SLOT_NAMES:
                slots.append((member, end))
            end = member.header_offset

        for parts in paths:
            if any(paths.get(parts[:index]) is False for index in range(1, len(parts))):
                raise ValueError("ZIP member path descends through a file")
        if len(slots) != 1:
            raise ValueError(f"ZIP must contain exactly one {_SLOT} or rep_{_SLOT} member")
        member, end = slots[0]
        return _read_member(stream, member, end)


def _read_member(stream: BinaryIO, member: ZipInfo, end: int) -> bytes:
    stream.seek(member.header_offset)
    header = stream.read(_LOCAL.size)
    if len(header) != _LOCAL.size:
        raise ValueError("truncated ZIP member header")
    sig, _, flags, method, _, _, crc, packed, unpacked, name_size, extra_size = _LOCAL.unpack(
        header
    )
    if (
        sig != b"PK\x03\x04"
        or flags != member.flag_bits
        or method != member.compress_type
        or stream.tell() + name_size + extra_size + member.compress_size > end
    ):
        raise ValueError("invalid ZIP member header or extent")
    integers = ((crc, member.CRC), (packed, member.compress_size), (unpacked, member.file_size))
    if any(actual != expected and not (flags & 8 and actual == 0) for actual, expected in integers):
        raise ValueError("inconsistent ZIP member length or CRC")
    encoding = "utf-8" if flags & 0x0800 else "cp437"
    if stream.read(name_size).decode(encoding) != member.orig_filename:
        raise ValueError("inconsistent ZIP member name")
    _check_extra(stream.read(extra_size))

    # Read only this member; check the true expanded length before accepting its CRC.
    decoder = zlib.decompressobj(-15) if method == ZIP_DEFLATED else None
    remaining = member.compress_size
    data = bytearray()
    while remaining:
        block = stream.read(min(_CHUNK, remaining))
        if not block:
            raise ValueError("truncated ZIP member data")
        remaining -= len(block)
        if decoder is not None:
            block = decoder.decompress(block, member.file_size - len(data) + 1)
            if decoder.eof and (decoder.unused_data or remaining):
                raise ValueError("unexpected data after ZIP deflate stream")
        data.extend(block)
        if len(data) > member.file_size:
            raise ValueError("ZIP member exceeds its declared expansion")
    if (
        (decoder is not None and not decoder.eof)
        or len(data) != member.file_size
        or zlib.crc32(data) != member.CRC
    ):
        raise ValueError("invalid ZIP member data or CRC")
    return bytes(data)


@contextmanager
def _baseline_parent(path: Path) -> Generator[int]:
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                info = os.fstat(fd)
                if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
                    raise ValueError("unsafe directory for baseline creation") from None
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("baseline parent must be owned by you and writable only by you")
        yield fd
    finally:
        os.close(fd)


def _reuse_baseline(parent: int, path: Path, data: bytes) -> bool:
    try:
        entry = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return False
    try:
        if not stat.S_ISREG(entry.st_mode) or stat.S_IMODE(entry.st_mode) != 0o400:
            raise ValueError("existing baseline must be a regular file with mode 0400")
        # The detached source was already parsed. Bind the existing inode to those exact bytes.
        existing, current = _baseline(path)
        if existing != data:
            raise ValueError("existing baseline differs from the input")
        if not _unchanged(entry, current):
            raise ValueError("existing baseline changed while reading")
    except (OSError, ValueError) as exc:
        raise FileExistsError(f"refusing to overwrite {path}: {exc}") from exc
    return True


def _publish(path: Path, data: bytes) -> None:
    with _baseline_parent(path.parent) as parent:
        if _reuse_baseline(parent, path, data):
            return
        # An unnamed inode has no intermediate path or extra hard link for another import to see.
        try:
            fd = os.open(".", os.O_TMPFILE | os.O_WRONLY, 0o600, dir_fd=parent)
        except OSError as exc:
            if exc.errno in {errno.EISDIR, errno.EOPNOTSUPP}:
                raise ValueError("baseline destination filesystem must support O_TMPFILE") from exc
            raise
        try:
            if os.write(fd, data) != len(data):
                raise OSError("incomplete baseline copy")
            os.fchmod(fd, 0o400)
            os.fsync(fd)
            try:
                os.link(f"/proc/self/fd/{fd}", path.name, dst_dir_fd=parent, follow_symlinks=True)
            except FileExistsError:
                if not _reuse_baseline(parent, path, data):
                    raise
        finally:
            os.close(fd)


def _import_save(input_file: str | Path, config: str | Path | Config | None) -> tuple[Path, str]:
    settings = load_config(config)
    source = Path(input_file).expanduser().absolute()
    target = settings.admission.baseline_file
    _check_paths(source, target, settings.paths.game_dir)
    extension = source.suffix.casefold()
    if extension not in {".zip", ".dat"}:
        raise ValueError("input must be a .dat file or a .zip archive")
    with _open_source(source, _ZIP_LIMIT if extension == ".zip" else _MAX_BYTES) as (stream, size):
        if extension == ".zip":
            data = _read_zip(stream, size)
        else:
            data = stream.read(size + 1)
            if len(data) != size:
                raise ValueError("input size changed while reading")

    menu_difficulty(data)  # Also verifies the J835 structure and every unlock bit.
    digest = hashlib.sha256(data).hexdigest()
    expected = settings.admission.baseline_sha256
    if expected is not None and digest != expected:
        raise ValueError(
            f"validated J835 save SHA-256 is {digest}, which differs from the configured baseline; "
            f'to use this template, set admission.baseline_sha256 = "{digest}" '
            "in your local configuration and rerun"
        )
    _publish(target, data)
    return target, digest


def import_save(input_file: str | Path, config: str | Path | Config | None = None) -> Path:
    """Publish a read-only baseline, checking an existing pin before writing."""
    return _import_save(input_file, config)[0]


def main() -> None:
    """Import the user's detached save using the same configuration as the launcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="detached J835 .dat file or .zip archive")
    parser.add_argument("--config", type=Path, help="TOML settings to overlay on the defaults")
    args = parser.parse_args()
    try:
        path, digest = _import_save(args.input, args.config)
    except (OSError, ValueError, BadZipFile, NotImplementedError, zlib.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Baseline ready: {path}")
    print("[admission]")
    print(f'baseline_sha256 = "{digest}"')


if __name__ == "__main__":
    main()

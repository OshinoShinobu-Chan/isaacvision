"""Bounded, integrity-checked local diagnostic traces."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import json
import os
import secrets
import shutil
import stat
import struct
import sys
from collections.abc import Generator, Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from types import TracebackType

import numpy as np
from PIL import Image

from isaacvision.config.paths import nonprivate_path

from ..bridge.actions import ESC
from ..config import MAX_PIXELS, validate_size

_KINDS = {"reset", "step", "fault", "close"}
_MAX_JSON = 1_048_576
_MAX_ENTRIES = 100_000
_MAX_MANIFEST = 16 * 1024 * 1024
_MAX_RECORD_TOTAL = 64 * 1024 * 1024
# Allow the full RGB payload plus row filters, compression, and chunk overhead.
_MAX_PNG = 3 * MAX_PIXELS + 1024 * 1024
_MANIFEST = "manifest.json"


def _json_bytes(value: object) -> bytes:
    try:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("value must be finite JSON data") from exc
    if len(data) > _MAX_JSON:
        raise ValueError("JSON value exceeds size limit")
    return data


def _validate_json(value: object, budget: int, depth: int = 0) -> int:
    if depth > 32:
        raise ValueError("JSON nesting exceeds limit")
    # Charge a lower bound on the serialized bytes before traversing shared
    # containers repeatedly or encoding large strings and integers.
    if budget <= 0:
        raise ValueError("JSON value exceeds size limit")
    budget -= 1
    if isinstance(value, dict):
        if len(value) > 10_000:
            raise ValueError("invalid JSON object")
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("invalid JSON object key")
            budget = _validate_json(item, budget - len(key) - 1, depth + 1)
    elif isinstance(value, list):
        if len(value) > 100_000:
            raise ValueError("JSON array exceeds limit")
        for item in value:
            budget = _validate_json(item, budget, depth + 1)
    elif isinstance(value, str):
        budget -= len(value)
    elif isinstance(value, int):
        budget -= max(0, (value.bit_length() - 1) // 4)
    elif value is not None and not (isinstance(value, float) and np.isfinite(value)):
        raise ValueError("value must contain only finite JSON types")
    if budget < 0:
        raise ValueError("JSON value exceeds size limit")
    return budget


def _absolute_path(path: Path) -> Path:
    if not path.name or ".." in path.parts or "\0" in os.fspath(path):
        raise ValueError("path traversal is not allowed")
    return nonprivate_path(path)


def _open_directory(name: str, parent: int | None = None, *, search_only: bool = False) -> int:
    access = getattr(os, "O_PATH", os.O_RDONLY) if search_only else os.O_RDONLY
    try:
        return os.open(name, access | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    except OSError as exc:
        if exc.errno in (errno.ENOTDIR, errno.ELOOP):
            raise ValueError(f"path component must be a real directory: {name}") from exc
        raise


@contextmanager
def _directory(path: Path, *, create: bool = False) -> Generator[int]:
    descriptor = _open_directory(path.anchor, search_only=True)
    try:
        for part in path.parts[1:]:
            try:
                child = _open_directory(part, descriptor, search_only=True)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child = _open_directory(part, descriptor, search_only=True)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _subdirectory(root: int, name: str) -> Generator[int | None]:
    try:
        descriptor = _open_directory(name, root)
    except FileNotFoundError:
        yield None
    else:
        try:
            yield descriptor
        finally:
            os.close(descriptor)


def _same_directory(parent: int, name: str, descriptor: int) -> bool:
    try:
        entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return os.path.samestat(entry, os.fstat(descriptor))


@contextmanager
def _staging(target: Path, *, create_parent: bool) -> Generator[tuple[int, str, int]]:
    if sys.platform != "linux":
        raise OSError(errno.ENOTSUP, "atomic replay publication requires Linux", target)
    with _directory(target.parent, create=create_parent) as parent:
        try:
            os.stat(target.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), target)
        name = f".isaacvision-replay-{secrets.token_hex(16)}"
        os.mkdir(name, mode=0o700, dir_fd=parent)
        try:
            descriptor = _open_directory(name, parent)
        except BaseException:
            os.rmdir(name, dir_fd=parent)
            raise
        try:
            yield parent, name, descriptor
        finally:
            try:
                if _same_directory(parent, name, descriptor):
                    shutil.rmtree(name, dir_fd=parent)
            finally:
                os.close(descriptor)


def _rename_noreplace(source_fd: int, source: str, target_fd: int, target: Path) -> None:
    # Linux renameat2 makes the absence check part of the directory/file rename.
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise OSError(errno.ENOSYS, "renameat2 is unavailable", target) from exc
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    rename_noreplace = 1
    result = renameat2(
        source_fd, os.fsencode(source), target_fd, os.fsencode(target.name), rename_noreplace
    )
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)


def _check_parent(target: Path, parent: int) -> None:
    with _directory(target.parent) as current:
        if not os.path.samestat(os.fstat(parent), os.fstat(current)):
            raise ValueError("destination parent changed during write")


def _write_file(directory: int, name: str, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    descriptor = os.open(name, flags, 0o666, dir_fd=directory)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(data)
    finally:
        os.close(descriptor)


def _read_regular(directory: int | None, name: str, limit: int) -> bytes:
    if directory is None:
        raise ValueError("trace is missing a directory")
    info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"invalid or oversized file: {name}")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(name, flags, dir_fd=directory)
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or not os.path.samestat(info, opened)
            or opened.st_size != info.st_size
        ):
            raise ValueError(f"file changed: {name}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            data = stream.read(opened.st_size + 1)
    finally:
        os.close(descriptor)
    if len(data) != info.st_size:
        raise ValueError(f"file changed or oversized: {name}")
    return data


def _decode_json(data: bytes) -> object:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        value = json.loads(data, object_pairs_hook=unique_object)
        _validate_json(value, len(data))
        return value
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid trace JSON") from exc


def _validate_record_image(record: object, has_image: bool) -> dict[str, object]:
    if not isinstance(record, dict):
        raise ValueError("record must have a supported kind")
    kind = record.get("kind")
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ValueError("record must have a supported kind")
    if kind in {"fault", "close"}:
        if has_image:
            raise ValueError("fault/close must not have RGB")
        return record

    transition = record.get("transition")
    paused = record.get("paused")
    state = record.get("state")
    state_paused = state.get("paused") if isinstance(state, dict) else None
    # Block menu images even when the pause receipt is incomplete or inconsistent.
    if transition == "pause" or paused or state_paused:
        if has_image:
            raise ValueError("pause records must not have RGB")
        received = record.get("received")
        if not (
            kind == "step"
            and transition == "pause"
            and paused is True
            and type(state_paused) is int
            and state_paused == 1
            and record.get("valid") is True
            and record.get("paired") is True
            and type(received) is int
            and received == ESC
        ):
            raise ValueError("invalid pause receipt")
    elif not has_image:
        raise ValueError("reset and non-pause steps require RGB")
    return record


def _image_bytes(rgb: int | None, index: int, digest: str) -> bytes:
    data = _read_regular(rgb, f"{index:06d}.png", _MAX_PNG)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("trace RGB integrity check failed")
    return data


def _declared_size(header: dict) -> tuple[int, int] | None:
    if "size" not in header:
        return None
    size = header["size"]
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError("trace size must be [width, height]")
    return validate_size(*size)


def _declared_minimap(header: dict) -> bool | None:
    if "hide_minimap" not in header:
        return None
    if type(header["hide_minimap"]) is not bool:
        raise ValueError("trace hide_minimap must be a boolean")
    return header["hide_minimap"]


def _image_size(width: int, height: int, expected: tuple[int, int] | None) -> tuple[int, int]:
    if expected is None:
        return validate_size(width, height)
    if (width, height) != expected:
        raise ValueError("RGB image size does not match trace size")
    return expected


def _png_size(data: bytes, expected: tuple[int, int] | None) -> tuple[int, int]:
    # Check the PNG signature and the dimensions in IHDR before opening the image.
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        raise ValueError("invalid RGB image")
    width, height = struct.unpack_from(">II", data, 16)
    return _image_size(width, height, expected)


def _check_file_set(directory: int | None, expected: set[str]) -> None:
    if directory is not None:
        readable = _open_directory(".", directory)
        try:
            with os.scandir(readable) as entries:
                for entry in entries:
                    if entry.name not in expected:
                        raise ValueError("trace file set does not match manifest")
                    expected.remove(entry.name)
        finally:
            os.close(readable)
    if expected:
        raise ValueError("trace file set does not match manifest")


@contextmanager
def _trace_directories(root: int) -> Generator[tuple[int, int | None, int | None]]:
    with _subdirectory(root, "records") as records, _subdirectory(root, "rgb") as rgb:
        yield root, records, rgb


def _load(
    root: int, records: int | None, rgb: int | None
) -> tuple[dict[str, object], list[tuple[dict[str, object], str | None]]]:
    expected_root = {"metadata.json", _MANIFEST}
    if records is not None:
        expected_root.add("records")
    if rgb is not None:
        expected_root.add("rgb")
    _check_file_set(root, expected_root)
    metadata_data = _read_regular(root, "metadata.json", _MAX_JSON)
    metadata = _decode_json(metadata_data)
    manifest = _decode_json(_read_regular(root, _MANIFEST, _MAX_MANIFEST))
    if not isinstance(metadata, dict) or not isinstance(manifest, dict):
        raise ValueError("invalid trace header")
    if metadata.get("training_eligible") is not False:
        raise ValueError("trace metadata must mark training_eligible false")
    if (
        type(manifest.get("version")) is not int
        or manifest["version"] != 1
        or manifest.get("metadata_sha256") != hashlib.sha256(metadata_data).hexdigest()
    ):
        raise ValueError("metadata integrity check failed")
    size = _declared_size(metadata)
    manifest_dimensions = _declared_size(manifest)
    if size is not None and manifest_dimensions is not None and size != manifest_dimensions:
        raise ValueError("metadata size does not match manifest size")
    size = size or manifest_dimensions
    mode = _declared_minimap(metadata)
    bound = _declared_minimap(manifest)
    if mode is not None and bound is not None and mode != bound:
        raise ValueError("metadata hide_minimap does not match manifest")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) > _MAX_ENTRIES:
        raise ValueError("invalid trace entry list")
    output: list[tuple[dict[str, object], str | None]] = []
    record_total = 0
    expected_records = set()
    expected_rgb = set()
    for index, item in enumerate(entries):
        if not isinstance(item, dict) or set(item) != {"record", "rgb"}:
            raise ValueError("invalid manifest entry")
        rec_name = f"{index:06d}.json"
        image_name = f"{index:06d}.png" if item.get("rgb") is not None else None
        expected_records.add(rec_name)
        if image_name:
            expected_rgb.add(image_name)
        for key, directory, name in (
            ("record", records, rec_name),
            ("rgb", rgb, image_name),
        ):
            digest = item.get(key)
            if name is None:
                continue
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("invalid digest")
            limit = (
                min(_MAX_JSON, _MAX_RECORD_TOTAL - record_total) if key == "record" else _MAX_PNG
            )
            data = _read_regular(directory, name, limit)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("trace integrity check failed")
            if key == "record":
                record_total += len(data)
                record = _validate_record_image(_decode_json(data), image_name is not None)
                output.append((record, item["rgb"]))
            else:
                size = _png_size(data, size)
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format != "PNG" or image.size != size or image.mode != "RGB":
                            raise ValueError("invalid RGB image")
                        image.verify()
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                    raise ValueError("invalid RGB image") from exc
    _check_file_set(records, expected_records)
    _check_file_set(rgb, expected_rgb)
    return metadata, output


class Recorder:
    """Collects a bounded local diagnostic trace and publishes it on clean close.

    Notes:
        On Linux, publishes to a new directory using atomic non-replacing rename.
        Use a single writer and keep the destination's parent in place while
        recording. Appends are validated before storage; a storage failure aborts
        the recording. A trace becomes visible after validation and atomic rename.
        RGB frames use the size declared in metadata, bound by the caller, or
        inferred from the first frame, in order of availability.
        A launch binds one minimap mode for the entire trace in the manifest.
        Successful Esc pause steps store only their receipts. Other steps and
        resets require RGB frames; fault and close records have none.
        This class does not enforce event timing.

    Attributes:
        path (Path): New destination directory; must not exist or be a symlink.
        metadata (dict): Finite JSON object with `training_eligible` false.
            Optional `size` is `[width, height]` in pixels. If supplied,
            `hide_minimap` must be a boolean matching the launch.
        max_bytes (int): Positive upper bound for the published trace.
    """

    def __init__(self, path: Path, metadata: dict, *, max_bytes: int) -> None:
        original = Path(path)
        absolute = _absolute_path(original)
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        _validate_json(metadata, _MAX_JSON)
        if not isinstance(metadata, dict) or metadata.get("training_eligible") is not False:
            raise ValueError("metadata must mark training_eligible false")
        self._size = _declared_size(metadata)
        self._hide_minimap = _declared_minimap(metadata)
        self.path = original
        self.metadata = dict(metadata)
        self.max_bytes = max_bytes
        metadata_data = _json_bytes(self.metadata)
        if len(metadata_data) > max_bytes:
            raise ValueError("metadata exceeds max_bytes")
        self._target = absolute
        self._staging = _staging(absolute, create_parent=True)
        self._parent, self._stage_name, self._stage = self._staging.__enter__()
        self._closed = False
        try:
            self._entries: list[dict] = []
            os.mkdir("records", dir_fd=self._stage)
            os.mkdir("rgb", dir_fd=self._stage)
            _write_file(self._stage, "metadata.json", metadata_data)
            self._used = len(metadata_data)
            self._metadata_digest = hashlib.sha256(metadata_data).hexdigest()
            self._manifest_items_size = 0
            self._record_total = 0
        except BaseException:
            self.abort()
            raise

    def __enter__(self) -> "Recorder":
        if self._closed:
            raise ValueError("recorder is closed")
        return self

    def bind_size(self, size: tuple[int, int]) -> None:
        """Set the native RGB size in pixels, or confirm the already known size."""
        if self._closed:
            raise ValueError("recorder is closed")
        if not isinstance(size, tuple) or len(size) != 2:
            raise ValueError("RGB size must be a (width, height) tuple")
        size = validate_size(*size)
        if self._size is not None and self._size != size:
            raise ValueError("RGB size does not match trace size")
        self._size = size

    def bind_minimap(self, hide_minimap: bool) -> None:
        """Bind the session's display mode before writing any frames."""
        if self._closed:
            raise ValueError("recorder is closed")
        if type(hide_minimap) is not bool:
            raise ValueError("trace hide_minimap must be a boolean")
        if self._hide_minimap is hide_minimap:
            return
        if self._entries or self._hide_minimap is not None:
            raise ValueError("hide_minimap does not match the existing trace")
        self._hide_minimap = hide_minimap

    def _manifest_bytes(self, size: tuple[int, int] | None, entries: list[dict]) -> bytes:
        manifest = {"version": 1, "metadata_sha256": self._metadata_digest, "entries": entries}
        if size is not None:
            manifest["size"] = size
        if self._hide_minimap is not None:
            manifest["hide_minimap"] = self._hide_minimap
        return json.dumps(manifest, separators=(",", ":")).encode()

    def append(self, record: dict, rgb: np.ndarray | None) -> None:
        if self._closed:
            raise ValueError("recorder is closed")
        _validate_json(record, _MAX_JSON)
        _validate_record_image(record, rgb is not None)
        record_data = _json_bytes(record)
        if len(self._entries) >= _MAX_ENTRIES:
            raise ValueError("record count limit exceeded")
        image_data = None
        size = self._size
        if rgb is not None:
            if (
                not isinstance(rgb, np.ndarray)
                or rgb.ndim != 3
                or rgb.shape[2] != 3
                or rgb.dtype != np.uint8
            ):
                raise ValueError("rgb must be uint8 with shape (height, width, 3)")
            height, width, _ = rgb.shape
            size = _image_size(width, height, self._size)
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="PNG", optimize=False, compress_level=1)
            image_data = buffer.getvalue()
            if len(image_data) > _MAX_PNG:
                raise ValueError("encoded RGB exceeds size limit")
        index = len(self._entries)
        record_name = f"{index:06d}.json"
        entry = {
            "record": hashlib.sha256(record_data).hexdigest(),
            "rgb": hashlib.sha256(image_data).hexdigest() if image_data is not None else None,
        }
        entry_size = len(json.dumps(entry, separators=(",", ":")).encode())
        manifest_size = (
            len(self._manifest_bytes(size, []))
            + self._manifest_items_size
            + entry_size
            + len(self._entries)
        )
        record_total = self._record_total + len(record_data)
        if manifest_size > _MAX_MANIFEST or record_total > _MAX_RECORD_TOTAL:
            raise ValueError("trace size limit exceeded")
        if (
            self._used
            + len(record_data)
            + (len(image_data) if image_data is not None else 0)
            + manifest_size
            > self.max_bytes
        ):
            raise ValueError("append would exceed max_bytes")
        try:
            with ExitStack() as stack:
                records = _open_directory("records", self._stage)
                stack.callback(os.close, records)
                _write_file(records, record_name, record_data)
                if image_data is not None:
                    images = _open_directory("rgb", self._stage)
                    stack.callback(os.close, images)
                    _write_file(images, f"{index:06d}.png", image_data)
        except BaseException:
            self.abort()
            raise
        self._entries.append(entry)
        self._size = size
        self._used += len(record_data) + (len(image_data) if image_data is not None else 0)
        self._record_total = record_total
        self._manifest_items_size += entry_size

    def close(self) -> None:
        if self._closed:
            return
        try:
            manifest = self._manifest_bytes(self._size, self._entries)
            if len(manifest) > _MAX_MANIFEST:
                raise ValueError("manifest exceeds size limit")
            if self._used + len(manifest) > self.max_bytes:
                raise ValueError("trace exceeds max_bytes")
            _write_file(self._stage, _MANIFEST, manifest)
            with _trace_directories(self._stage) as directories:
                _load(*directories)
            _check_parent(self._target, self._parent)
            if not _same_directory(self._parent, self._stage_name, self._stage):
                raise ValueError("staging directory changed during write")
            _rename_noreplace(self._parent, self._stage_name, self._parent, self._target)
        finally:
            self.abort()

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            self._staging.__exit__(None, None, None)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def _frames(
    entries: list[tuple[dict[str, object], str | None]], rgb: int | None
) -> Generator[tuple[dict, np.ndarray | None]]:
    for index, (record, digest) in enumerate(entries):
        image = None
        if digest is not None:
            # Recheck the bytes at consumption without keeping the entire trace in memory.
            data = _image_bytes(rgb, index, digest)
            with Image.open(io.BytesIO(data)) as source:
                image = np.asarray(source).copy()
        yield record, image


@contextmanager
def open_trace(path: Path) -> Generator[tuple[dict, Iterator[tuple[dict, np.ndarray | None]]]]:
    """Read the metadata and stream frames from one verified directory while it stays open."""
    with _directory(_absolute_path(Path(path))) as root, _trace_directories(root) as directories:
        meta, entries = _load(*directories)
        with closing(_frames(entries, directories[2])) as stream:
            yield meta, stream


def metadata(path: Path) -> dict:
    """Return metadata after validating the complete trace and all stored frames."""
    with open_trace(path) as (meta, _):
        return meta


def frames(path: Path) -> Iterator[tuple[dict, np.ndarray | None]]:
    """Yield records in append order after validating the complete trace."""
    with open_trace(path) as (_, stream):
        yield from stream


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and inspect a local diagnostic trace")
    parser.add_argument("path", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        with _directory(_absolute_path(args.path)) as root, _trace_directories(root) as directories:
            root, records, rgb = directories
            meta, contents = _load(root, records, rgb)
            print(json.dumps(meta, ensure_ascii=False, indent=2))
            if args.index < 0 or args.index >= len(contents):
                raise ValueError("record index out of range")
            record, digest = contents[args.index]
            print(json.dumps(record, ensure_ascii=False, indent=2))
            if args.output is None:
                return 0
            if digest is None:
                raise ValueError("selected record has no RGB frame")
            data = _image_bytes(rgb, args.index, digest)
        output = _absolute_path(args.output)
        with _staging(output, create_parent=False) as (parent, _, stage):
            _write_file(stage, "frame.png", data)
            _check_parent(output, parent)
            _rename_noreplace(stage, "frame.png", parent, output)
        return 0
    except (OSError, ValueError) as exc:
        print(f"replay error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

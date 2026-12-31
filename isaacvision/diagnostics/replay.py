"""Bounded, integrity-checked local diagnostic traces."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import sys
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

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


def _validate_json(value: object, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("JSON nesting exceeds limit")
    if isinstance(value, dict):
        if len(value) > 10_000 or any(not isinstance(k, str) for k in value):
            raise ValueError("invalid JSON object")
        for item in value.values():
            _validate_json(item, depth + 1)
    elif isinstance(value, list):
        if len(value) > 100_000:
            raise ValueError("JSON array exceeds limit")
        for item in value:
            _validate_json(item, depth + 1)
    elif value is None or isinstance(value, (str, bool, int)):
        return
    elif isinstance(value, float) and np.isfinite(value):
        return
    else:
        raise ValueError("value must contain only finite JSON types")


def _path_parts(path: Path) -> tuple[Path, Path]:
    path = Path(path)
    if not path.name or ".." in path.parts:
        raise ValueError("path traversal is not allowed")
    absolute = Path(os.path.abspath(path))
    for parent in (absolute.parent, *absolute.parent.parents):
        if parent.exists() and parent.is_symlink():
            raise ValueError("symlink path component is not allowed")
    return path, absolute


def _read_regular(path: Path, limit: int) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError(f"invalid or oversized file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) != info.st_size or len(data) > limit:
        raise ValueError(f"file changed or oversized: {path.name}")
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
        _validate_json(value)
        return value
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("invalid trace JSON") from exc


def _image_bytes(root: Path, index: int, digest: str) -> bytes:
    data = _read_regular(root / f"rgb/{index:06d}.png", _MAX_PNG)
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


def _png_size(data: bytes, expected: tuple[int, int] | None) -> tuple[int, int]:
    # Check the PNG signature and the dimensions in IHDR before opening the image.
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
        raise ValueError("invalid RGB image")
    size = validate_size(*struct.unpack_from(">II", data, 16))
    if expected is not None and size != expected:
        raise ValueError("RGB image size does not match trace size")
    return size


def _load(path: Path) -> tuple[dict, list[tuple[dict, str | None]], tuple[int, int] | None]:
    _, root = _path_parts(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("trace path must be a real directory")
    for entry in root.iterdir():
        if entry.is_symlink():
            raise ValueError("trace contains a symlink")
        if not (
            entry.name in {"metadata.json", _MANIFEST}
            or (entry.name == "records" and entry.is_dir())
            or (entry.name == "rgb" and entry.is_dir())
        ):
            raise ValueError("trace contains unexpected files")
    metadata_data = _read_regular(root / "metadata.json", _MAX_JSON)
    metadata = _decode_json(metadata_data)
    manifest = _decode_json(_read_regular(root / _MANIFEST, _MAX_MANIFEST))
    if not isinstance(metadata, dict) or not isinstance(manifest, dict):
        raise ValueError("invalid trace header")
    if metadata.get("training_eligible") is not False or metadata.get("authorized") is not True:
        raise ValueError("invalid trace authorization metadata")
    if (
        manifest.get("version") != 1
        or manifest.get("metadata_sha256") != hashlib.sha256(metadata_data).hexdigest()
    ):
        raise ValueError("metadata integrity check failed")
    size = _declared_size(metadata)
    manifest_dimensions = _declared_size(manifest)
    if size is not None and manifest_dimensions is not None and size != manifest_dimensions:
        raise ValueError("metadata size does not match manifest size")
    size = size or manifest_dimensions
    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) > _MAX_ENTRIES:
        raise ValueError("invalid trace entry list")
    output: list[tuple[dict, str | None]] = []
    record_total = 0
    expected_files = {"metadata.json", _MANIFEST}
    for index, item in enumerate(entries):
        if not isinstance(item, dict) or set(item) != {"record", "rgb"}:
            raise ValueError("invalid manifest entry")
        rec_name = f"{index:06d}.json"
        image_name = f"{index:06d}.png" if item.get("rgb") is not None else None
        expected_files.add(f"records/{rec_name}")
        if image_name:
            expected_files.add(f"rgb/{image_name}")
        for key, rel in (
            ("record", f"records/{rec_name}"),
            ("rgb", f"rgb/{image_name}" if image_name else None),
        ):
            digest = item.get(key)
            if rel is None:
                if digest is not None:
                    raise ValueError("unexpected image digest")
                continue
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("invalid digest")
            limit = _MAX_JSON if key == "record" else _MAX_PNG
            info = (root / rel).lstat()
            if key == "record":
                record_total += info.st_size
                if record_total > _MAX_RECORD_TOTAL:
                    raise ValueError("total record bytes exceed limit")
            data = _read_regular(root / rel, limit)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("trace integrity check failed")
            if key == "record":
                record = _decode_json(data)
                if not isinstance(record, dict) or record.get("kind") not in _KINDS:
                    raise ValueError("invalid record")
                if (record["kind"] in {"reset", "step"}) != (image_name is not None):
                    raise ValueError("record/image mismatch")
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
    actual = set()
    actual_dirs = set()
    for base, dirs, files in os.walk(root, followlinks=False):
        for dirname in dirs:
            directory = Path(base) / dirname
            if directory.is_symlink():
                raise ValueError("trace contains a symlink")
            actual_dirs.add(directory.relative_to(root).as_posix())
        for filename in files:
            actual.add((Path(base) / filename).relative_to(root).as_posix())
    if actual != expected_files or actual_dirs != {
        name for name in ("records", "rgb") if (root / name).exists()
    }:
        raise ValueError("trace file set does not match manifest")
    for directory in ("records", "rgb"):
        sub = root / directory
        if sub.exists() and not sub.is_dir():
            raise ValueError("invalid trace directory")
    return metadata, output, size


class Recorder:
    """Collects a bounded local diagnostic trace and publishes it on clean close.

    Notes:
        The target must be a new directory. Appends are ordered and validated
        before storage; a trace becomes visible only after successful context exit.
        RGB frames use the size declared in metadata, bound by the caller, or
        inferred from the first frame, in order of availability.
        This class does not enforce event timing or caller authorization.

    Attributes:
        path (Path): New destination directory; must not exist or be a symlink.
        metadata (dict): Finite JSON object with `training_eligible` false and
            `authorized` true. Optional `size` is `[width, height]` in pixels.
        max_bytes (int): Positive upper bound for the published trace.
    """

    def __init__(self, path: Path, metadata: dict, *, max_bytes: int):
        original, absolute = _path_parts(Path(path))
        if absolute.exists() or absolute.is_symlink():
            raise FileExistsError(absolute)
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        _validate_json(metadata)
        if (
            not isinstance(metadata, dict)
            or metadata.get("training_eligible") is not False
            or metadata.get("authorized") is not True
        ):
            raise ValueError("metadata must mark training_eligible false and authorized true")
        self._size = _declared_size(metadata)
        self.path = original
        self.metadata = dict(metadata)
        self.max_bytes = max_bytes
        absolute.parent.mkdir(parents=True, exist_ok=True)
        if absolute.parent.is_symlink():
            raise ValueError("symlink parent is not allowed")
        self._target = absolute
        self._temp = Path(tempfile.mkdtemp(prefix=".isaacvision-replay-", dir=absolute.parent))
        try:
            self._closed = False
            self._entries: list[dict] = []
            (self._temp / "records").mkdir()
            (self._temp / "rgb").mkdir()
            metadata_data = _json_bytes(self.metadata)
            if len(metadata_data) > max_bytes:
                raise ValueError("metadata exceeds max_bytes")
            (self._temp / "metadata.json").write_bytes(metadata_data)
            self._used = len(metadata_data)
            self._metadata_digest = hashlib.sha256(metadata_data).hexdigest()
            self._manifest_items_size = 0
            self._record_total = 0
        except BaseException:
            shutil.rmtree(self._temp, ignore_errors=True)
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

    def _manifest_bytes(self, size: tuple[int, int] | None, entries: list[dict]) -> bytes:
        manifest = {"version": 1, "metadata_sha256": self._metadata_digest, "entries": entries}
        if size is not None:
            manifest["size"] = size
        return json.dumps(manifest, separators=(",", ":")).encode()

    def append(self, record: dict, rgb: np.ndarray | None) -> None:
        if self._closed:
            raise ValueError("recorder is closed")
        _validate_json(record)
        if not isinstance(record, dict) or record.get("kind") not in _KINDS:
            raise ValueError("record must have a supported kind")
        has_image = record["kind"] in {"reset", "step"}
        if has_image != (rgb is not None):
            raise ValueError("reset/step require RGB; fault/close require None")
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
            size = validate_size(width, height)
            if self._size is not None and size != self._size:
                raise ValueError("RGB image size does not match trace size")
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="PNG", optimize=False, compress_level=1)
            image_data = buffer.getvalue()
            if len(image_data) > _MAX_PNG:
                raise ValueError("encoded RGB exceeds size limit")
        index = len(self._entries)
        record_name = f"{index:06d}.json"
        image_name = f"{index:06d}.png" if image_data is not None else None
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
        (self._temp / "records" / record_name).write_bytes(record_data)
        if image_data is not None:
            (self._temp / "rgb" / image_name).write_bytes(image_data)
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
            (self._temp / _MANIFEST).write_bytes(manifest)
            _load(self._temp)
            if self._target.exists() or self._target.is_symlink():
                raise FileExistsError(self._target)
            os.rename(self._temp, self._target)
        except Exception:
            shutil.rmtree(self._temp, ignore_errors=True)
            raise
        finally:
            self._closed = True

    def abort(self) -> None:
        if not self._closed:
            shutil.rmtree(self._temp, ignore_errors=True)
            self._closed = True

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def metadata(path: Path) -> dict:
    """Return metadata after validating the complete trace and all stored frames."""
    return _load(Path(path))[0]


def frames(path: Path) -> Iterator[tuple[dict, np.ndarray | None]]:
    """Yield records in append order after validating the complete trace."""
    root = Path(path)
    _, entries, size = _load(root)
    for index, (record, digest) in enumerate(entries):
        image = None
        if digest is not None:
            data = _image_bytes(root, index, digest)
            _png_size(data, size)
            with Image.open(io.BytesIO(data)) as source:
                image = np.asarray(source).copy()
        yield record, image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and inspect a local diagnostic trace")
    parser.add_argument("path", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        meta, contents, _ = _load(args.path)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        if args.index < 0 or args.index >= len(contents):
            raise ValueError("record index out of range")
        record, digest = contents[args.index]
        print(json.dumps(record, ensure_ascii=False, indent=2))
        if args.output is not None:
            if digest is None:
                raise ValueError("selected record has no RGB frame")
            data = _image_bytes(args.path, args.index, digest)
            _, output_path = _path_parts(args.output)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(output_path, flags, 0o666)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(data)
            except Exception:
                try:
                    output_path.unlink()
                except FileNotFoundError:
                    pass
                raise
        return 0
    except (OSError, ValueError) as exc:
        print(f"replay error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

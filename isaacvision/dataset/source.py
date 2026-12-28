"""Strict, read-only ``iv-source/1`` verification on Linux and Windows.

Verification proves the package's framing, bytes and cross-references; it
does not certify the capture environment, authorship or completeness of
the recorded commands. The returned manifest always remains ``pending``.
``iter_source`` preflights the entire sealed segment, including every footer,
before yielding. It then reopens checked files and streams one record at a
time; callers must not change the segment while reading it.

The common environment fields are ``game``, ``config``, ``mods``, ``resources``,
``fonts``, ``shaders``, ``capture``, ``os``, ``gpu``, ``render_pipeline``, and
``options``. Their fingerprints and semantics are interpreted by the registered
backend. Snapshot ``resources`` is a list of ``{path, sha256}`` references
(optionally with resource metadata); ``draw_groups`` is a list of objects
with unique ASCII ``id``s. Offline candidates are a JSON object or array.
Direct values use the display field names (e.g. ``coins``, ``extra_lives``),
with ``price.coins`` a frame-local object-ID to count mapping.
Nested file references use the same ``path``/``sha256`` pair. Extra evidence
is data only and is interpreted solely by explicitly registered local code.
Controlled scene entries carry the ``plan_id``, ``episode_id``, and
``step_id`` corresponding to their index key.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import zlib
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import BinaryIO

import zstandard as zstd

from isaacvision.capture import archive
from isaacvision.capture.aspect import matches_aspect
from isaacvision.capture.lossless import Decoder as LosslessDecoder
from isaacvision.capture.trace import trace_summary

__all__ = [
    "DEVICE_PATTERN",
    "IDENTIFIER_PATTERN",
    "MAX_JSON_BYTES",
    "SEQUENCE_FIELDS",
    "SHA256_PATTERN",
    "TOKEN_PATTERN",
    "UUID_PATTERN",
    "SourceError",
    "iter_records",
    "iter_source",
    "open_package",
    "parse_json",
    "parse_json_object",
    "require_frame_uid",
    "require_list",
    "require_match",
    "require_object",
    "require_same",
    "require_uint",
    "verified_source",
    "verify_source",
]

SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
UUID_PATTERN = re.compile(r"[0-9a-f]{32}")
IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,255}")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,255}")
_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,127}")
_BLOCK_NAME = re.compile(r"block-[A-Za-z0-9_-]+\.ivc")
DEVICE_PATTERN = re.compile(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", re.IGNORECASE)
_CODE_SUFFIXES = {
    ".exe", ".dll", ".sys", ".scr", ".com", ".msi", ".so", ".dylib",
    ".py", ".pyc", ".pyd", ".lua", ".luac", ".js", ".mjs", ".wasm",
    ".bat", ".cmd", ".ps1", ".sh", ".vbs", ".jar", ".class", ".pth", ".lnk",
}
_CORE = {"source.json", "environment.json", "frames.jsonl.zst", "summary.json"}
_ENV = {
    "game", "config", "mods", "resources", "fonts", "shaders", "capture",
    "os", "gpu", "render_pipeline", "options",
}
_DIRECT = {
    "extra_lives", "coins", "bombs", "keys", "soul_charges", "blood_charges", "poop_mana",
    "price.coins",
}
SEQUENCE_FIELDS = ("frame_id", "present_seq", "timestamp_ns")
_BINDING = ("frame_uid", "bind_token", "present_seq", "environment_sha256")
_DIAGNOSTIC_FIELDS = {"log_begin", "log_end", "observation", "raw_xxh3_64"}
MAX_JSON_BYTES = 32 * 1024 * 1024
_MAX_LINE = 1024 * 1024
_MAX_FILES = 250_000
_MAX_FRAMES = 100_000
_MAX_FILE_BYTES = 200_000_000_000
_MAX_PACKAGE_BYTES = 200_000_000_000
_ZSTD_BLOCK_BYTES = 128 * 1024
_ZSTD_WINDOW_BYTES = 32 * 1024 * 1024
_IO_CHUNK = 1024 * 1024
_REPARSE_POINT = 0x400


class SourceError(ValueError):
    """Signal that a pending capture package cannot be read safely.

    Notes:
        The error is fatal for the segment, including on a streaming read.

    Attributes:
        None.
    """


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SourceError(message)


def require_object(value: object, where: str) -> dict:
    """Return a JSON object or raise with the supplied context."""
    _require(type(value) is dict, f"{where}: expected JSON object")
    return value


def require_list(value: object, where: str) -> list:
    """Return a JSON array or raise with the supplied context."""
    _require(type(value) is list, f"{where}: expected JSON array")
    return value


def require_match(pattern: re.Pattern, value: object, where: str) -> str:
    """Return an identifier or digest string matching ``pattern``."""
    _require(type(value) is str and pattern.fullmatch(value) is not None,
             f"{where}: invalid identifier or digest")
    return value


def require_uint(value: object, where: str, maximum: int = 2**64 - 1) -> int:
    """Return a bounded non-negative integer."""
    _require(type(value) is int and 0 <= value <= maximum,
             f"{where}: expected non-negative integer within bounds")
    return value


def require_same(data: dict, expected: dict, where: str) -> None:
    """Require exact typed equality for each expected field."""
    for key, value in expected.items():
        other = data.get(key)
        _require(key in data and type(value) is type(other) and other == value,
                 f"{where}: {key} mismatch")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    _require(math.isfinite(number), "non-finite JSON number")
    return number


def _invalid_constant(value: str) -> None:
    raise SourceError(f"invalid JSON constant {value}")


def parse_json(raw: bytes, where: str) -> object:
    """Parse strict UTF-8 JSON, rejecting duplicates, non-finite values and surrogates."""
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                           parse_float=_finite_float, parse_constant=_invalid_constant)
        # JSON escapes can produce lone surrogates even after a strict UTF-8 decode.
        for item in _nodes(value):
            if type(item) is str:
                item.encode("utf-8")
            elif type(item) is dict:
                for key in item:
                    key.encode("utf-8")
        return value
    except (ValueError, RecursionError) as exc:
        raise SourceError(f"{where}: {exc}") from exc


def parse_json_object(raw: bytes, where: str) -> dict:
    """Parse strict JSON and require a top-level object."""
    return require_object(parse_json(raw, where), where)


def _nodes(value: object) -> Iterator[object]:
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nodes(child)


def _parts(path: object) -> tuple[str, ...]:
    _require(type(path) is str and 0 < len(path) <= 512, "invalid package path")
    parts = tuple(path.split("/"))
    _require(len(parts) <= 32, "excessive package path depth")
    for part in parts:
        _require(_COMPONENT.fullmatch(part) is not None and not part.endswith((".", " "))
                 and not DEVICE_PATTERN.fullmatch(part.split(".")[0].rstrip(" ")),
                 f"unsafe or non-portable package path: {path!r}")
        suffix = Path(part).suffix.lower()
        _require(suffix not in _CODE_SUFFIXES and suffix not in {".part", ".tmp"},
                 f"code or unsealed file in package: {path!r}")
    return parts


def _regular(info: os.stat_result, path: str) -> None:
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
             and not getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
             and (os.name == "nt" or not info.st_mode & 0o111),
             f"expected a regular non-executable file without links: {path}")


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _windows_handle(path: Path, *, directory: bool):
    """Open the final path component without traversing reparse points."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    # Read-only share: pin each opened component against concurrent rename and
    # modification while using its path. BACKUP_SEMANTICS permits directories.
    handle = create(str(path), 0x80000000, 1, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        tag = (wintypes.DWORD * 2)()
        if not query(handle, 9, ctypes.byref(tag), ctypes.sizeof(tag)):
            raise ctypes.WinError(ctypes.get_last_error())
        _require(not tag[0] & _REPARSE_POINT and bool(tag[0] & 0x10) == directory,
                 f"unexpected Windows reparse point or file type: {path.name}")
        yield handle
    finally:
        close(handle)


class _Package:
    def __init__(self, root: Path):
        self.root = Path(os.path.abspath(root))
        self.entries: dict[str, dict] = {}
        self.signatures: dict[str, tuple[int, ...]] = {}
        self.resources_by_digest: dict[str, str] = {}

    @contextmanager
    def anchor(self):
        if os.name == "nt":
            with _windows_handle(self.root, directory=True):
                self.anchor_dir = self.root
                yield
        else:
            self.anchor_dir = os.open(self.root, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
            try:
                yield
            finally:
                os.close(self.anchor_dir)

    @contextmanager
    def directory(self, parts):
        with ExitStack() as stack:
            current = self.anchor_dir
            for part in parts:
                if os.name == "nt":
                    current = current / part
                    stack.enter_context(_windows_handle(current, directory=True))
                else:
                    current = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY,
                                      dir_fd=current)
                    stack.callback(os.close, current)
            yield current

    @contextmanager
    def open(self, path: str) -> Iterator[BinaryIO]:
        parts = _parts(path)
        with self.directory(parts[:-1]) as directory, ExitStack() as stack:
            if os.name == "nt":
                import msvcrt

                leaf = directory / parts[-1]
                handle = stack.enter_context(_windows_handle(leaf, directory=False))
                listed = os.stat(leaf, follow_symlinks=False)
                _regular(listed, path)
                # Duplicate so the Python fd and Windows context own separate handles.
                duplicate = _windows_duplicate(handle)
                try:
                    fd = msvcrt.open_osfhandle(duplicate, os.O_RDONLY | os.O_BINARY)
                except OSError:
                    _windows_close(duplicate)
                    raise
            else:
                listed = os.stat(parts[-1], follow_symlinks=False, dir_fd=directory)
                _regular(listed, path)
                fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=directory)
            try:
                stream = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                before = os.fstat(stream.fileno())
                if os.name == "nt":
                    # Windows directory/leaf handles prevent path replacement.
                    # Use a path stat while held for a portable file identity.
                    _require(stat.S_ISREG(before.st_mode) and before.st_size == listed.st_size,
                             f"file type or size changed during open: {path}")
                    signature = _signature(listed)
                else:
                    _regular(before, path)
                    signature = _signature(before)
                    _require(_signature(listed) == signature, f"file changed during open: {path}")
                expected = self.signatures.setdefault(path, signature)
                _require(expected == signature, f"sealed file changed: {path}")
                yield stream
                after = (os.stat(leaf, follow_symlinks=False) if os.name == "nt"
                         else os.fstat(stream.fileno()))
                _regular(after, path)
                _require(_signature(after) == signature, f"sealed file changed during read: {path}")

    def inventory(self) -> None:
        remaining = set(self.entries) | {"source.json"}
        directories = set()
        for path in remaining:
            parts = path.split("/")
            directories.update("/".join(parts[:i]) for i in range(1, len(parts)))

        def scan(parts):
            with self.directory(parts) as directory, os.scandir(directory) as entries:
                for entry in entries:
                    path = "/".join((*parts, entry.name))
                    # Windows DirEntry.stat() does not report inode or nlink.
                    info = (os.stat(directory / entry.name, follow_symlinks=False) if os.name == "nt"
                            else entry.stat(follow_symlinks=False))
                    _require(not getattr(info, "st_file_attributes", 0) & _REPARSE_POINT,
                             f"unexpected Windows reparse point: {path}")
                    if path in directories and stat.S_ISDIR(info.st_mode):
                        scan((*parts, entry.name))
                    else:
                        _require(path in remaining, f"undeclared or colliding entry: {path}")
                        _regular(info, path)
                        _require(self.signatures.get(path, _signature(info)) == _signature(info),
                                 f"sealed file changed: {path}")
                        remaining.remove(path)

        scan(())
        _require(not remaining, "missing declared package files")

    def json(self, path: str) -> dict:
        with self.open(path) as stream:
            raw = stream.read(MAX_JSON_BYTES + 1)
            _require(len(raw) <= MAX_JSON_BYTES, f"JSON exceeds size limit: {path}")
            if path in self.entries:
                _require(hashlib.sha256(raw).hexdigest() == self.entries[path]["sha256"],
                         f"JSON digest mismatch: {path}")
            return parse_json_object(raw, path)

    @contextmanager
    def open_resource(self, path: str, expected: str) -> Iterator[BinaryIO]:
        with self.open(path) as stream:
            digest = hashlib.sha256()
            remaining = self.entries[path]["bytes"]
            while remaining:
                data = _exact(stream, min(_IO_CHUNK, remaining))
                digest.update(data)
                remaining -= len(data)
            _require(not stream.read(1) and digest.hexdigest() == expected,
                     f"resource digest mismatch: {path}")
            stream.seek(0)
            yield stream

    def ref(self, value: object, where: str, *, entry: bool = False) -> dict:
        ref = require_object(value, where)
        path = ref.get("path")
        _parts(path)
        digest = require_match(SHA256_PATTERN, ref.get("sha256"), where)
        _require(path in self.entries and self.entries[path]["sha256"] == digest,
                 f"{where}: unresolved reference {path}")
        if entry:
            _require(set(ref) == {"path", "sha256"} and path.startswith("evidence/")
                     and path.endswith(".json"), f"{where}: expected evidence JSON reference")
        else:
            _require(path not in _CORE and not _BLOCK_NAME.fullmatch(path),
                     f"{where}: resource points into archive or index")
            previous = self.resources_by_digest.setdefault(digest, path)
            _require(previous == path, f"{where}: same resource content stored under two paths")
        return ref

    def references(self, value: object, where: str) -> dict[str, str]:
        refs = {}
        for item in _nodes(value):
            if not isinstance(item, dict):
                continue
            if "path" in item and "sha256" in item:
                ref = self.ref(item, where)
                refs[ref["path"]] = ref["sha256"]
            for key, child in item.items():
                if key.endswith("_ref") and child is not None:
                    ref = self.ref(child, f"{where}.{key}")
                    refs[ref["path"]] = ref["sha256"]
                elif key.endswith("_refs"):
                    for value_ref in require_list(child, f"{where}.{key}"):
                        ref = self.ref(value_ref, f"{where}.{key}")
                        refs[ref["path"]] = ref["sha256"]
        return refs


@contextmanager
def open_package(root: Path):
    """Open a package directory for pinned, read-only access.

    Notes:
        The yielded handle owns a pinned anchor for the lifetime of the
        context and only opens regular files below ``root``.
    """
    package = _Package(root)
    with package.anchor():
        yield package


def _windows_duplicate(handle: int) -> int:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    process = kernel.GetCurrentProcess
    process.restype = wintypes.HANDLE
    duplicate = kernel.DuplicateHandle
    duplicate.argtypes = [wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE,
                          ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD,
                          wintypes.BOOL, wintypes.DWORD]
    result = wintypes.HANDLE()
    current = process()
    if not duplicate(current, handle, current, ctypes.byref(result), 0, False, 2):
        raise ctypes.WinError(ctypes.get_last_error())
    return result.value


def _windows_close(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    close = ctypes.WinDLL("kernel32").CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close(handle)


def _exact(stream: BinaryIO, length: int) -> bytes:
    data = stream.read(length)
    _require(len(data) == length, "truncated source file")
    return data


def _index_chunks(stream: BinaryIO) -> Iterator[bytes]:
    """Feed one standard Zstd frame to the decoder one bounded block at a time.

    ``stream_reader`` can terminate silently on incomplete input. Feeding
    compressed blocks individually keeps emitted chunks bounded while still
    allowing the decoder's EOF and checksum validation (even for unknown
    frame content size).
    """
    prefix = _exact(stream, 5)
    _require(prefix[:4] == b"\x28\xb5\x2f\xfd", "invalid Zstandard index magic")
    flags = prefix[4]
    single_segment = bool(flags & 32)
    size_field = (int(single_segment), 2, 4, 8)[flags >> 6]
    dict_field = (0, 1, 2, 4)[flags & 3]
    header = prefix + _exact(stream, int(not single_segment) + size_field + dict_field)
    params = zstd.get_frame_parameters(header)
    _require(not params.dict_id and params.window_size <= _ZSTD_WINDOW_BYTES,
             "unsupported Zstandard index dictionary or window size")
    decoder = zstd.ZstdDecompressor(max_window_size=_ZSTD_WINDOW_BYTES).decompressobj()
    decoder.decompress(header)
    while True:
        block = _exact(stream, 3)
        code = int.from_bytes(block, "little")
        kind, size = (code >> 1) & 3, code >> 3
        _require(kind != 3 and size <= _ZSTD_BLOCK_BYTES, "invalid Zstandard index block")
        payload = _exact(stream, 1 if kind == 1 else size)
        yield decoder.decompress(block + payload)
        if code & 1:
            break
    if flags & 4:
        yield decoder.decompress(_exact(stream, 4))
    _require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
             and not stream.read(1), "truncated Zstandard index or trailing bytes")


def _index_rows(stream: BinaryIO) -> Iterator[dict]:
    partial = b""
    for chunk in _index_chunks(stream):
        *whole, partial = (partial + chunk).split(b"\n")
        for line in whole:
            _require(0 < len(line) <= _MAX_LINE, "empty or oversized frame index row")
            yield parse_json_object(line, "frames.jsonl.zst")
        _require(len(partial) <= _MAX_LINE, "oversized frame index row")
    if partial:
        yield parse_json_object(partial, "frames.jsonl.zst")


def _read_block(stream: BinaryIO, size: int) -> Iterator[tuple[dict, bytes]]:
    """Read the existing IVC1 wire layout with stricter source metadata rules.

    The legacy reader accepts HEVC and permissive JSON and opens paths itself.
    Share its limits, structs and bounded decompressor on the already checked
    handle, and use the same IVL1/IVT1 decoders.
    """
    header = _exact(stream, archive.BLOCK_HEADER.size)
    magic, codec, width, height = archive.BLOCK_HEADER.unpack(header)
    _require(magic == b"IVC1" and codec == archive.LOSSLESS_CODEC,
             "iv-source/1 requires lossless IVC1")
    _require(matches_aspect(width, height), "unsupported source frame aspect ratio")
    decoder = LosslessDecoder(width, height)
    digest = hashlib.sha256()
    count = 0
    while True:
        marker = _exact(stream, 4)
        if marker == b"IVE1":
            _, frames, length, expected = archive.BLOCK_FOOTER.unpack(
                marker + _exact(stream, archive.BLOCK_FOOTER.size - 4))
            _require(count > 0 and frames == count and length == size == stream.tell()
                     and expected == digest.digest() and not stream.read(1),
                     "invalid IVC1 footer or trailing bytes")
            return
        head = marker + _exact(stream, archive.RECORD_HEADER.size - 4)
        marker, meta_size, pixels_size, trace_size, checksum = archive.RECORD_HEADER.unpack(head)
        body_size = meta_size + pixels_size + trace_size
        _require(marker == b"IVR1" and 0 < meta_size <= archive.MAX_META_BYTES + 1024
                 and 0 < pixels_size <= archive.MAX_ENCODED_BYTES
                 and 0 < trace_size <= archive.MAX_TRACE_BYTES + 1024
                 and body_size <= archive.MAX_META_BYTES + archive.MAX_ENCODED_BYTES + archive.MAX_TRACE_BYTES + 1024
                 and stream.tell() + body_size + archive.BLOCK_FOOTER.size <= size,
                 "invalid IVC1 record header or payload lengths")
        body = _exact(stream, body_size)
        _require(zlib.crc32(body, zlib.crc32(head[:-4])) == checksum, "IVC1 record CRC mismatch")
        digest.update(head)
        digest.update(body)
        meta = parse_json_object(archive.decompress_bounded(body[:meta_size], archive.MAX_META_BYTES), "IVC1 meta")
        require_same(meta, {"width": width, "height": height, "training_eligible": False}, "IVC1 meta")
        _not_diagnostic(meta, "IVC1 meta")
        offset = meta_size + pixels_size
        trace = archive.decompress_bounded(body[offset:], archive.MAX_TRACE_BYTES)
        actual = trace_summary(trace)
        trace_keys = {"trace_truncated", "draw_count", "trace_events"}
        _require(meta.keys() & trace_keys == actual.keys(), "IVC1 trace fields do not match IVT1")
        require_same(meta, actual, "IVT1")
        bgra = decoder.decode(body[meta_size:offset])
        _require(require_uint(meta.get("raw_crc32"), "IVC1 raw_crc32", 2**32 - 1) == zlib.crc32(bgra),
                 "IVC1 raw pixel CRC mismatch")
        count += 1
        yield meta, bgra


def _not_diagnostic(data: dict, where: str) -> None:
    _require(not (data.keys() & _DIAGNOSTIC_FIELDS)
             and data.get("association") != "log_byte_interval_unverified"
             and data.get("replay_complete", False) is False
             and data.get("training_eligible", False) is False,
             f"{where}: legacy diagnostic association or self-declared eligibility")


def _manifest(package: _Package) -> tuple[dict, dict, dict[str, str]]:
    manifest = package.json("source.json")
    require_same(manifest, {"format": "iv-source/1", "schema_version": "2.0",
                     "view_profile": "iv480-area-v1", "state": "pending"}, "source.json")
    _not_diagnostic(manifest, "source.json")
    _require(manifest.get("origin") in ("human", "controlled"), "invalid source origin")
    for key in ("session_id", "run_id", "segment_id"):
        require_match(UUID_PATTERN, manifest.get(key), key)
    for key in ("backend_id", "backend_version"):
        require_match(IDENTIFIER_PATTERN, manifest.get(key), key)
    env_digest = require_match(SHA256_PATTERN, manifest.get("environment_sha256"), "environment_sha256")
    frames = require_uint(manifest.get("frames"), "frame count", _MAX_FRAMES)
    _require(frames > 0, "empty source segment")
    files = require_list(manifest.get("files"), "manifest files")
    _require(len(files) <= _MAX_FILES, "too many source files")
    names = {"source.json": "source.json"}
    blocks = {}
    size_sum = 0
    for raw_entry in files:
        entry = require_object(raw_entry, "manifest file")
        _require(entry.keys() == {"path", "bytes", "sha256"}, "invalid manifest file entry")
        path = entry["path"]
        parts = _parts(path)
        _require(path not in package.entries and path != "source.json", "duplicate manifest path")
        for index in range(1, len(parts) + 1):
            name = "/".join(parts[:index])
            _require(names.setdefault(name.lower(), name) == name, "case-colliding package paths")
            if index < len(parts):
                _require(name not in package.entries and name != "source.json", "file/directory collision")
        digest = require_match(SHA256_PATTERN, entry["sha256"], f"{path} digest")
        size = require_uint(entry["bytes"], f"{path} size", _MAX_FILE_BYTES)
        size_sum += size
        _require(size_sum <= _MAX_PACKAGE_BYTES, "source segment exceeds size limit")
        if path.lower().endswith(".ivc"):
            _require(_BLOCK_NAME.fullmatch(path) is not None and digest not in blocks
                     and 0 < size <= archive.MAX_BLOCK_BYTES, "invalid or colliding IVC1 file")
            blocks[digest] = path
        package.entries[path] = entry
    _require(blocks and _CORE - {"source.json"} <= package.entries.keys(), "missing source core files")
    _require(package.entries["environment.json"]["sha256"] == env_digest, "environment digest mismatch")
    package.inventory()
    for path, entry in package.entries.items():
        with package.open(path) as stream:
            _require(os.fstat(stream.fileno()).st_size == entry["bytes"], f"file length mismatch: {path}")
            if path.lower().endswith(".json"):
                _require(entry["bytes"] <= MAX_JSON_BYTES, f"JSON exceeds size limit: {path}")
                raw = _exact(stream, entry["bytes"])
                _require(not stream.read(1) and hashlib.sha256(raw).hexdigest() == entry["sha256"],
                         f"file digest mismatch: {path}")
                package.references(parse_json(raw, path), path)
                continue
            # Resource bytes are never executed or loaded as modules, even when
            # their format is opaque. Reject obvious executable payloads.
            prefix = stream.read(64)
            pe_offset = int.from_bytes(prefix[60:64], "little")
            executable = prefix.startswith((b"\x7fELF", b"#!", b"\x00asm\x01", b"\x1bLua"))
            if len(prefix) == 64 and prefix.startswith(b"MZ") and 64 <= pe_offset <= entry["bytes"] - 4:
                stream.seek(pe_offset)
                executable = stream.read(4) == b"PE\0\0"
                stream.seek(len(prefix))
            _require(not executable,
                     f"executable payload in source: {path}")
            digest = hashlib.sha256(prefix)
            remaining = entry["bytes"] - len(prefix)
            while remaining:
                chunk = _exact(stream, min(_IO_CHUNK, remaining))
                digest.update(chunk)
                remaining -= len(chunk)
            _require(not stream.read(1) and digest.hexdigest() == entry["sha256"],
                     f"file digest mismatch: {path}")
    environment = package.json("environment.json")
    for key in _ENV:
        value = environment.get(key)
        _require(type(value) in (str, dict, list) and (bool(value) or key == "mods"),
                 f"missing environment fingerprint: {key}")
    package.references(environment, "environment.json")
    summary = package.json("summary.json")
    require_same(summary, {"format": "IVC1", "codec": "lossless", "frames": frames,
                    "session_id": manifest["session_id"], "run_id": manifest["run_id"],
                    "training_eligible": False}, "summary.json")
    _not_diagnostic(summary, "summary.json")
    for key, expected in {"sealed_frames": frames, "partial_blocks": 0}.items():
        if key in summary:
            require_same(summary, {key: expected}, "summary.json")
    _require(summary.get("status") != "recording", "summary is not sealed")
    return manifest, environment, blocks


def _observation(observation: dict) -> None:
    values = require_object(observation.get("external_values"), "external_values")
    _require(values.keys() <= {"screen_playable", "boss_hp_on_bottom", "player_character_id"},
             "external_values contains an undeclared context field")
    for key, value in values.items():
        if value is None:
            continue
        if key == "player_character_id":
            require_uint(value, key, 40)
        else:
            _require(type(value) is bool, f"external_values.{key}: expected bool or null")
    direct = require_object(observation.get("direct_values"), "direct_values")
    _require(direct.keys() <= _DIRECT, "direct_values contains a non-whitelisted field")
    for key, value in direct.items():
        if value is None:
            continue
        if key == "price.coins":
            for target, count in require_object(value, key).items():
                require_match(IDENTIFIER_PATTERN, target, "price target")
                if count is not None:
                    require_uint(count, key)
        else:
            require_uint(value, key)
    _require(type(observation.get("offline_candidates")) in (dict, list),
             "missing offline candidate collection")


def _snapshot(package: _Package, snapshot: dict, manifest: dict) -> None:
    require_same(snapshot, {key: manifest[key] for key in ("backend_id", "backend_version")}, "snapshot")
    resources = require_list(snapshot.get("resources"), "snapshot resources")
    _require(bool(resources), "snapshot has no independently checked resources")
    paths = set()
    for value in resources:
        path = package.ref(value, "snapshot resource")["path"]
        _require(path not in paths, "duplicate snapshot resource")
        paths.add(path)
    groups = require_list(snapshot.get("draw_groups"), "snapshot draw_groups")
    _require(bool(groups), "snapshot has no draw groups")
    ids = set()
    for group in groups:
        group_id = require_match(IDENTIFIER_PATTERN, require_object(group, "draw group").get("id"), "draw group id")
        _require(group_id not in ids, "duplicate snapshot draw group")
        ids.add(group_id)


def require_frame_uid(row: dict, manifest: dict) -> str:
    """Validate and return the frame UID bound to its source origin."""
    uid = row.get("frame_uid")
    _require(type(uid) is str and len(uid) <= 775, "invalid frame_uid")
    if manifest["origin"] == "human":
        _require(uid == f"h:{manifest['session_id']}:{row['frame_id']}", "invalid human frame_uid")
    else:
        parts = uid.split(":")
        _require(len(parts) == 4 and parts[0] == "c", "invalid controlled frame_uid")
        require_match(SHA256_PATTERN, parts[1], "plan_id")
        require_match(SHA256_PATTERN, parts[2], "episode_id")
        require_match(IDENTIFIER_PATTERN, parts[3], "step_id")
    return uid


def iter_records(package: _Package, manifest: dict, blocks: dict[str, str]):
    """Yield decoded source rows for an already verified package handle."""
    ids, tokens, frame_evidence = set(), set(), set()
    unreferenced_blocks = set(blocks)
    last = (-1, -1, -1)
    count = 0
    with package.open("frames.jsonl.zst") as stream, ExitStack() as block_stack:
        block_digest = None
        records = iter(())
        for row in _index_rows(stream):
            count += 1
            _require(count <= manifest["frames"], "extra frame index rows")
            seq = tuple(require_uint(row.get(key), key) for key in SEQUENCE_FIELDS)
            _require(all(a > b for a, b in zip(seq, last)), "non-increasing source frame sequence")
            last = seq
            uid = require_frame_uid(row, manifest)
            token = require_match(TOKEN_PATTERN, row.get("bind_token"), "bind_token")
            _require(uid not in ids and token not in tokens, "duplicate frame_uid or bind_token")
            ids.add(uid)
            tokens.add(token)
            digest = require_match(SHA256_PATTERN, row.get("block_sha256"), "block_sha256")
            if digest != block_digest:
                _require(next(records, None) is None, "IVC1 contains an unindexed record")
                block_stack.close()
                _require(digest in unreferenced_blocks, "missing, repeated or non-contiguous IVC1 block")
                unreferenced_blocks.remove(digest)
                path = blocks[digest]
                block = block_stack.enter_context(package.open(path))
                records = _read_block(block, package.entries[path]["bytes"])
                block_stack.callback(records.close)
                block_digest, record_index = digest, 0
            _require(require_uint(row.get("record_index"), "record_index") == record_index,
                     "non-contiguous IVC1 record_index")
            decoded = next(records, None)
            _require(decoded is not None, "indexed IVC1 record does not exist")
            meta, bgra = decoded
            record_index += 1
            matches = (*SEQUENCE_FIELDS, "width", "height", "frame_uid", "bind_token")
            _require(set(matches) <= row.keys(), "missing frame index fields")
            require_same(row, {key: meta[key] for key in ("width", "height")}, "frame index")
            require_same(meta, {"session_id": manifest["session_id"], **{key: row[key] for key in matches}},
                  "IVC1 metadata")
            require_same(row, {"pixels_sha256": hashlib.sha256(bgra).hexdigest()}, "frame index")
            _not_diagnostic(row, "frame index")
            identifiers = {key: manifest[key] for key in (
                "session_id", "run_id", "segment_id", "backend_id", "backend_version",
                "environment_sha256",
            )}
            linked = {**identifiers, **{key: row[key] for key in (
                *matches, "block_sha256", "record_index", "pixels_sha256",
            )}}
            for data, where in ((row, "frame index"), (meta, "IVC1 metadata")):
                require_same(data, {key: linked[key] for key in linked.keys() & data.keys()}, where)
            common = {key: linked[key] for key in _BINDING}
            evidence = {}
            for name in ("observation", "snapshot", "scene"):
                key = f"{name}_ref"
                if name == "scene" and manifest["origin"] == "human":
                    require_same(row, {key: None}, "human frame index")
                    continue
                path = package.ref(row.get(key), key, entry=True)["path"]
                _require(path not in frame_evidence, "reused frame evidence entry")
                frame_evidence.add(path)
                item = package.json(path)
                _not_diagnostic(item, path)
                if name != "scene":
                    require_same(item, common, path)
                else:
                    _, plan, episode, step = uid.split(":")
                    require_same(item, {"plan_id": plan, "episode_id": episode, "step_id": step}, path)
                require_same(item, {key: linked[key] for key in linked.keys() & item.keys()}, path)
                evidence[name] = item
                package.references(item, path)
            _observation(evidence["observation"])
            _snapshot(package, evidence["snapshot"], manifest)
            yield row, bgra, evidence["observation"], evidence["snapshot"]
        _require(next(records, None) is None, "IVC1 contains an unindexed record")
    _require(not unreferenced_blocks and count == manifest["frames"], "incomplete index or IVC1 coverage")
    _require(frame_evidence.isdisjoint(package.resources_by_digest.values()),
             "frame evidence entry is also referenced as a resource")


@contextmanager
def verified_source(root: Path, *, check_row=None):
    """Verify the entire segment, optionally checking each decoded input in the same scan.

    The private check may reject a row. It must not expose data before the
    complete block footers and package inventory have passed.
    """
    package = _Package(root)
    with ExitStack() as stack:
        try:
            stack.enter_context(package.anchor())
            manifest, environment, blocks = _manifest(package)
            with closing(iter_records(package, manifest, blocks)) as records:
                for record in records:
                    if check_row is not None:
                        check_row(package, manifest, record[0], record[1])
                    del record
            package.inventory()
        except SourceError:
            raise
        except (OSError, ValueError, RecursionError, zstd.ZstdError) as exc:
            raise SourceError(f"invalid iv-source/1 segment: {exc}") from exc
        # Keep the directory pinned. Errors from the consumer (e.g. a replay
        # failure) must retain their own class and applicable rule ID.
        yield package, manifest, environment, blocks


def verify_source(root: Path) -> dict:
    """Return the validated pending manifest; raise ``SourceError`` on rejection."""
    with verified_source(root) as (_, manifest, _, _):
        return manifest


def iter_source(root: Path) -> Iterator[tuple[dict, bytes, dict, dict]]:
    """Yield ``(index row, native BGRA8, observation, snapshot)`` after preflight."""
    with verified_source(root) as (package, manifest, _, blocks):
        yield from iter_records(package, manifest, blocks)
        package.inventory()

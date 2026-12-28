"""Bounded, checksummed persistence for diagnostic capture blocks."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import struct
import zlib
from collections.abc import Callable, Iterator

import zstandard as zstd

from isaacvision.capture.lossless import MAX_DIMENSION, MAX_PIXELS
from isaacvision.capture.lossless import Decoder as LosslessDecoder
from isaacvision.capture.lossless import Encoder as LosslessEncoder
from isaacvision.capture.trace import MAX_TRACE_BYTES, trace_summary

__all__ = [
    "BLOCK_FOOTER", "BLOCK_HEADER", "LOSSLESS_CODEC", "MAX_BLOCK_BYTES", "MAX_ENCODED_BYTES",
    "MAX_META_BYTES", "MAX_TRACE_BYTES", "RECORD_HEADER", "Archive", "QuotaError",
    "decompress_bounded", "read_block", "verify",
]

BLOCK_HEADER = struct.Struct(">4sBII")
RECORD_HEADER = struct.Struct(">4sIIII")
BLOCK_FOOTER = struct.Struct(">4sIQ32s")
_MAGIC = b"IVC1"
_REC_MAGIC = b"IVR1"
_END_MAGIC = b"IVE1"
LOSSLESS_CODEC, _HEVC = 0, 1
MAX_META_BYTES = 4 * 1024 * 1024
_MAX_RAW = MAX_PIXELS * 4
MAX_ENCODED_BYTES = _MAX_RAW + 1024 * 1024
MAX_BLOCK_BYTES = 512 * 1024 * 1024
_BLOCK_BYTES = 128 * 1024 * 1024
_BLOCK_SECONDS_NS = 5_000_000_000
_CLOSE_RESERVE = 64 * 1024
_ZSTD = zstd.ZstdCompressor(level=3)


class _ShortWriteError(OSError):
    def __init__(self, written: int, expected: int) -> None:
        super().__init__(f"short archive write: {written} of {expected} bytes")
        self.written = max(0, written)


class QuotaError(OSError):
    """Signal that the storage policy cannot safely accept more archive data.

    Notes:
        This is an ``OSError`` subtype so callers can handle quota denial
        alongside other persistence failures without treating it as validation.

    Attributes:
        None.
    """


def _dimensions(width: object, height: object) -> int:
    if (type(width) is not int or type(height) is not int
            or width <= 0 or height <= 0 or width > MAX_DIMENSION
            or height > MAX_DIMENSION or width * height > MAX_PIXELS):
        raise ValueError("invalid or excessive frame dimensions")
    return width * height * 4


def _check_meta(meta: object) -> tuple[dict, int, int, int]:
    if not isinstance(meta, dict):
        raise ValueError("meta must be a dict")  # noqa: TRY004 - malformed archive record
    for key in ("frame_id", "present_seq", "timestamp_ns", "width", "height"):
        if key not in meta:
            raise ValueError(f"meta missing {key}")
    ids = (meta["frame_id"], meta["present_seq"], meta["timestamp_ns"])
    if any(type(v) is not int or v < 0 for v in ids):
        raise ValueError("frame identifiers and timestamp must be non-negative ints")
    return meta, _dimensions(meta["width"], meta["height"]), meta["width"], meta["height"]


class Archive:
    """Persist diagnostic frames in independently decodable, atomic blocks.

    Notes:
        The supplied folder must already exist and be unique to this capture
        segment. Blocks are never overwritten. `can_write` is called before
        every record and before sealing, with a 64 KiB closing reserve included.
        Records contain JSON diagnostics, encoded BGRA8 pixels, and compressed
        trace bytes together; no training data is produced.

    Attributes:
        folder (pathlib.Path): Existing unique segment directory.
        codec (str): Pixel codec, either ``lossless`` or ``hevc``.
        bytes_written (int): Bytes written by this object, including an open
            partial block; starts at zero and excludes pre-existing files.
        frames (int): Successfully written frames, including an open block.
        sealed_frames (int): Frames in successfully published, finalized blocks.
        partial_blocks (int): Blocks started but not published, including an open block.
    """

    def __init__(self, folder: pathlib.Path, codec: str,
                 can_write: Callable[[int], bool], *,
                 video_factory: Callable[[int, int], object] | None = None) -> None:
        self.folder = pathlib.Path(folder)
        if not self.folder.is_dir():
            raise ValueError("folder must be an existing directory")
        if codec not in ("lossless", "hevc"):
            raise ValueError("codec must be 'lossless' or 'hevc'")
        if not callable(can_write):
            raise TypeError("can_write must be callable")
        self.codec = codec
        self._can_write = can_write
        self._video_factory = video_factory or _video_encoder
        self.bytes_written = 0
        self.frames = 0
        self.sealed_frames = 0
        self.partial_blocks = 0
        self._stream = None
        self._path: pathlib.Path | None = None
        self._width = self._height = 0
        self._encoder = None
        self._block_start = 0
        self._block_frames = 0
        self._last = None
        self._closed = False
        self._block_bytes = 0
        self._counter = 0
        self._poisoned = False
        self._write_blocked = False
        self._digest = hashlib.sha256()

    def _allowed(self, amount: int) -> None:
        if not self._can_write(max(0, amount) + _CLOSE_RESERVE):
            raise QuotaError("capture storage quota denied write/finalization")

    def _new_path(self) -> pathlib.Path:
        while True:
            self._counter += 1
            candidate = self.folder / f"block-{self._counter:06d}.ivc"
            if not candidate.exists() and not candidate.with_suffix(".ivc.part").exists():
                return candidate

    def _start(self, width: int, height: int, timestamp: int) -> None:
        self._allowed(BLOCK_HEADER.size)
        path = self._new_path()
        part = path.with_suffix(path.suffix + ".part")
        self._stream = part.open("xb")
        self.partial_blocks += 1
        self._path = path
        if self.codec == "lossless":
            self._encoder = LosslessEncoder(width, height)
        elif (self._encoder is None or self._width != width or self._height != height):
            self._encoder = self._video_factory(width, height)
        else:
            self._encoder.restart()
        self._width, self._height = width, height
        codec = LOSSLESS_CODEC if self.codec == "lossless" else _HEVC
        header = BLOCK_HEADER.pack(_MAGIC, codec, width, height)
        try:
            self._write_all(self._stream, header)
        except _ShortWriteError as exc:
            self.bytes_written += exc.written
            raise
        self.bytes_written += len(header)
        self._block_bytes = len(header)
        self._block_start = timestamp
        self._block_frames = 0
        self._poisoned = False
        self._write_blocked = False
        self._digest = hashlib.sha256()
        self._last = None

    def _seal(self) -> None:
        if self._stream is None:
            return
        stream, path = self._stream, self._path
        if self._poisoned or self._block_frames == 0:
            self._close_part(stream)
            return
        footer = BLOCK_FOOTER.pack(_END_MAGIC, self._block_frames,
                                   self._block_bytes + BLOCK_FOOTER.size, self._digest.digest())
        # Every accepted record left this 64 KiB reserve for a footer and close.
        self._allowed(0)
        try:
            self._write_all(stream, footer)
            self.bytes_written += len(footer)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            assert path is not None
            part = path.with_suffix(path.suffix + ".part")
            if path.exists():
                raise FileExistsError(path)
            os.rename(part, path)
        except OSError as exc:
            if isinstance(exc, _ShortWriteError):
                self.bytes_written += exc.written
            self._poisoned = True
            self._close_part(stream)
            raise
        self.sealed_frames += self._block_frames
        self.partial_blocks -= 1
        self._stream = None
        self._path = None
        if self.codec == "lossless":
            self._encoder = None
        self._last = None
        self._block_bytes += len(footer)

    @staticmethod
    def _write_all(stream, data: bytes) -> None:
        written = stream.write(data)
        if written != len(data):
            raise _ShortWriteError(written or 0, len(data))

    def _close_part(self, stream) -> None:
        try:
            stream.close()
        finally:
            self._stream = None
            self._path = None
            self._closed = True

    def write(self, meta: dict, pixels: bytes, trace: bytes) -> None:
        """Validate and persist one diagnostic frame atomically within a block."""
        if self._closed:
            raise ValueError("archive is closed")
        if self._poisoned:
            raise ValueError("archive stopped after a failed record")
        if self._write_blocked:
            raise QuotaError("archive stopped after a quota-denied frame")
        meta, raw_size, width, height = _check_meta(meta)
        if not isinstance(pixels, (bytes, bytearray, memoryview)) or memoryview(pixels).nbytes != raw_size:
            raise ValueError("pixels must be exactly width*height*4 BGRA8 bytes")
        if not isinstance(trace, (bytes, bytearray, memoryview)) or memoryview(trace).nbytes > MAX_TRACE_BYTES:
            raise ValueError("trace must be bytes-like and at most 256 KiB")
        now = (meta["frame_id"], meta["present_seq"], meta["timestamp_ns"])
        json_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":"),
                                allow_nan=False).encode("utf-8")
        if len(json_bytes) > MAX_META_BYTES:
            raise ValueError("meta exceeds size limit")
        meta_blob = _ZSTD.compress(json_bytes)
        trace_blob = _ZSTD.compress(bytes(trace))
        boundary = (self._stream is not None and
                    (width != self._width or height != self._height
                     or meta["timestamp_ns"] - self._block_start >= _BLOCK_SECONDS_NS
                     or self._block_bytes >= _BLOCK_BYTES))
        if self._last is not None and any(a <= b for a, b in zip(now, self._last)):
            raise ValueError("frame_id, present_seq, and timestamp_ns must increase")
        if boundary:
            self._seal()
        if self._stream is None:
            try:
                self._start(width, height, meta["timestamp_ns"])
            except Exception:
                if self._stream is not None:
                    self._poisoned = True
                raise
        try:
            encoded = self._encoder.encode(bytes(pixels))
        except Exception:
            self._poisoned = True
            raise
        if not isinstance(encoded, bytes) or not encoded or len(encoded) > MAX_ENCODED_BYTES:
            self._poisoned = True
            raise ValueError("encoder returned invalid or excessive pixel payload")
        body = meta_blob + encoded + trace_blob
        prefix = struct.pack(">4sIII", _REC_MAGIC, len(meta_blob), len(encoded), len(trace_blob))
        crc = zlib.crc32(prefix)
        crc = zlib.crc32(body, crc) & 0xffffffff
        record = RECORD_HEADER.pack(_REC_MAGIC, len(meta_blob), len(encoded), len(trace_blob), crc)
        amount = len(record) + len(body)
        try:
            self._allowed(amount)
        except QuotaError:
            # Encoding is stateful; don't let a retry reference a frame that
            # was refused storage. Previously completed records remain sealable.
            self._write_blocked = True
            raise
        if self._block_bytes + amount + BLOCK_FOOTER.size > MAX_BLOCK_BYTES:
            self._poisoned = True
            raise ValueError("block exceeds size limit")
        try:
            self._write_all(self._stream, record + body)
        except OSError as exc:
            if isinstance(exc, _ShortWriteError):
                self.bytes_written += exc.written
            self._poisoned = True
            raise
        self.bytes_written += amount
        self._block_bytes += amount
        self._digest.update(record + body)
        self._block_frames += 1
        self.frames += 1
        self._last = now

    def close(self) -> None:
        """Seal the current block; repeated calls are harmless."""
        if self._closed:
            return
        try:
            self._seal()
        except Exception:
            if self._stream is not None:
                self._close_part(self._stream)
            raise
        self._closed = True


def _video_encoder(width: int, height: int):
    from isaacvision.capture.video import Encoder
    return Encoder(width, height)


def _read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated archive block")
    return data


def decompress_bounded(payload: bytes, limit: int) -> bytes:
    """Decode exactly one bounded zstd frame and reject trailing bytes."""
    try:
        params = zstd.get_frame_parameters(payload)
    except zstd.ZstdError as exc:
        raise ValueError(f"invalid zstd frame header: {exc}") from exc
    if params.content_size in (zstd.CONTENTSIZE_UNKNOWN, zstd.CONTENTSIZE_ERROR):
        raise ValueError("zstd content size must be declared")
    if params.content_size > limit or params.window_size > max(limit, 1024):
        raise ValueError("zstd content/window exceeds declared bound")
    decoder = zstd.ZstdDecompressor(max_window_size=max(limit, 1024)).decompressobj()
    try:
        output = decoder.decompress(payload)
        output += decoder.flush()
    except zstd.ZstdError as exc:
        raise ValueError(f"zstd decompression failed: {exc}") from exc
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("truncated zstd frame or trailing bytes")
    if len(output) != params.content_size or len(output) > limit:
        raise ValueError("zstd decoded length mismatch")
    return output


def read_block(path: pathlib.Path, *, diagnostic: bool = False) -> Iterator[tuple[dict, bytes, bytes]]:
    """Validate IVC1 records, optionally checking the capture-specific IVT1 contract.

    Raises:
        ValueError: For partial, corrupt, oversized, invalid, or non-monotonic
            input. No malformed record is skipped.
    """
    path = pathlib.Path(path)
    if path.name.endswith(".part"):
        raise ValueError("partial block is not readable as a successful block")
    if path.stat().st_size > MAX_BLOCK_BYTES:
        raise ValueError("block exceeds size limit")
    with path.open("rb") as stream:
        header = _read_exact(stream, BLOCK_HEADER.size)
        magic, codec, width, height = BLOCK_HEADER.unpack(header)
        raw_size = _dimensions(width, height)
        if magic != _MAGIC or codec not in (LOSSLESS_CODEC, _HEVC):
            raise ValueError("invalid block header")
        decoder = (LosslessDecoder(width, height) if codec == LOSSLESS_CODEC
                   else _video_decoder(width, height))
        last = None
        count = 0
        digest = hashlib.sha256()
        block_length = BLOCK_HEADER.size
        while True:
            magic_part = stream.read(4)
            if len(magic_part) != 4:
                raise ValueError("missing or truncated block footer")
            if magic_part == _END_MAGIC:
                tail = _read_exact(stream, BLOCK_FOOTER.size - 4)
                _, declared_count, declared_length, declared_digest = BLOCK_FOOTER.unpack(
                    magic_part + tail
                )
                if count == 0 or declared_count != count:
                    raise ValueError("block footer frame count mismatch")
                if declared_length != block_length + BLOCK_FOOTER.size:
                    raise ValueError("block footer total length mismatch")
                if declared_digest != digest.digest():
                    raise ValueError("block digest mismatch")
                if stream.read(1):
                    raise ValueError("trailing bytes after block footer")
                return
            if magic_part != _REC_MAGIC:
                raise ValueError("invalid record or footer magic")
            head = magic_part + _read_exact(stream, RECORD_HEADER.size - 4)
            rec_magic, ml, pl, tl, crc = RECORD_HEADER.unpack(head)
            if (rec_magic != _REC_MAGIC or not 1 <= ml <= MAX_META_BYTES + 1024
                    or not 1 <= pl <= MAX_ENCODED_BYTES or not 1 <= tl <= MAX_TRACE_BYTES + 1024):
                raise ValueError("invalid record lengths or magic")
            if ml + pl + tl > MAX_META_BYTES + MAX_ENCODED_BYTES + MAX_TRACE_BYTES + 1024:
                raise ValueError("record exceeds size limit")
            body = _read_exact(stream, ml + pl + tl)
            prefix = struct.pack(">4sIII", rec_magic, ml, pl, tl)
            actual = zlib.crc32(body, zlib.crc32(prefix)) & 0xffffffff
            if actual != crc:
                raise ValueError("record CRC mismatch")
            try:
                meta_raw = decompress_bounded(body[:ml], MAX_META_BYTES)
                trace_raw = decompress_bounded(body[ml + pl:], MAX_TRACE_BYTES)
                meta = json.loads(meta_raw.decode("utf-8"))
                meta, expected, mw, mh = _check_meta(meta)
            except (zstd.ZstdError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
                raise ValueError(f"invalid compressed metadata/trace: {exc}") from exc
            if (mw, mh) != (width, height) or expected != raw_size:
                raise ValueError("record dimensions differ from block")
            if diagnostic:
                fields = ("trace_truncated", "draw_count", "trace_events")
                counters = {key: meta[key] for key in fields if key in meta}
                expected_trace = trace_summary(trace_raw)
                if counters != expected_trace or any(
                    type(counters[k]) is not type(v) for k, v in expected_trace.items()
                ):
                    raise ValueError("trace counters do not match IVT1 events")
            now = (meta["frame_id"], meta["present_seq"], meta["timestamp_ns"])
            if last is not None and any(a <= b for a, b in zip(now, last)):
                raise ValueError("non-monotonic frame identifiers or timestamp")
            try:
                pixels = decoder.decode(body[ml:ml + pl])
            except Exception as exc:
                raise ValueError(f"pixel decode failed: {exc}") from exc
            if len(pixels) != raw_size:
                raise ValueError("decoded pixel length mismatch")
            if codec == LOSSLESS_CODEC and "raw_crc32" in meta and zlib.crc32(pixels) != meta["raw_crc32"]:
                raise ValueError("lossless source checksum mismatch")
            last = now
            count += 1
            block_length += len(head) + len(body)
            digest.update(head + body)
            yield meta, pixels, trace_raw


def _video_decoder(width: int, height: int):
    from isaacvision.capture.video import Decoder
    return Decoder(width, height)


def verify(folder: pathlib.Path, *, diagnostic: bool = True) -> dict:
    """Validate finalized blocks recursively for offline diagnostic acceptance."""
    root = pathlib.Path(folder)
    result = {"blocks": 0, "frames": 0, "bytes": 0, "partial_blocks": 0, "errors": []}
    previous = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.endswith(".ivc.part"):
            result["partial_blocks"] += 1
        elif path.suffix == ".ivc":
            result["blocks"] += 1
            result["bytes"] += path.stat().st_size
            try:
                count = 0
                first = last = None
                for meta, _, _ in read_block(path, diagnostic=diagnostic):
                    seq = (meta["frame_id"], meta["present_seq"],
                           meta["timestamp_ns"])
                    if first is None:
                        first = seq
                    last = seq
                    count += 1
                result["frames"] += count
                # A fresh game process or run segment may start at frame 1.
                previous_last = previous.get(path.parent)
                if previous_last is not None and first is not None and any(
                    a <= b for a, b in zip(first, previous_last)
                ):
                    result["errors"].append(
                        f"{path}: sequence moved backwards across adjacent blocks"
                    )
                if last is not None:
                    previous[path.parent] = last
            except (OSError, ValueError, RuntimeError) as exc:
                result["errors"].append(f"{path}: {exc}")
    return result

"""Reversible frame pixel compression for capture plan A.

Wire format version 1 (``IVL1``), big-endian header followed by payload::

    offset size field
         0    4 magic = b"IVL1"
         4    1 kind  (0 = KEY, 1 = DIFF, 2 = SAME)
         5    4 payload_len (unsigned, exactly the bytes after this header)
         9    4 crc32 (zlib CRC-32 over header bytes [0:9] then payload)

Kinds:
    * ``KEY``: payload is an independent zstd (level 3) frame containing the
      complete BGRA8 frame, preserving the supplied row order.
    * ``DIFF``: payload is a zstd frame containing the byte-wise XOR of the
      current frame and the previous frame in the same encoder/decoder block.
    * ``SAME``: payload_len is 0; the frame equals the previous frame.

The first encoded frame of a new ``Encoder`` is always ``KEY``. A ``Decoder``
must start with ``KEY``; ``DIFF``/``SAME`` before any prior frame, corrupt or
truncated data, wrong payload lengths, and checksum mismatches all raise
``ValueError``. Dimensions are fixed per object and capped so malformed input
cannot trigger unbounded allocations. Pixel bytes are restored exactly.
"""

from __future__ import annotations

import struct
import zlib
from typing import NamedTuple

import numpy as np
import zstandard as zstd

__all__ = ["Encoder", "Decoder", "MAX_DIMENSION", "MAX_PIXELS"]

_MAGIC = b"IVL1"
_STRUCT = struct.Struct(">4sBII")
_HEADER_SIZE = _STRUCT.size
_CRC_PREFIX_SIZE = 9
_KEY = 0
_DIFF = 1
_SAME = 2
_ZSTD_LEVEL = 3

#: Largest accepted single-frame edge, in pixels.
MAX_DIMENSION = 16384
#: Largest accepted total pixels per frame (BGRA uses 4 bytes each).
MAX_PIXELS = 33_554_432


class _Frame(NamedTuple):
    kind: int
    payload: bytes


def _validate_dimensions(width: int, height: int) -> int:
    """Validate dimensions and return the expected byte count.

    Raises:
        ValueError: If either dimension is not a positive non-bool int, is
            above ``MAX_DIMENSION``, or ``width * height`` exceeds
            ``MAX_PIXELS``.
    """
    for name, value in (("width", width), ("height", height)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
        if value > MAX_DIMENSION:
            raise ValueError(f"{name} exceeds MAX_DIMENSION={MAX_DIMENSION}")
    if width * height > MAX_PIXELS:
        raise ValueError(f"frame pixels exceed MAX_PIXELS={MAX_PIXELS}")
    return width * height * 4


def _pack_frame(kind: int, payload: bytes) -> bytes:
    """Build a complete wire frame with CRC-32 over header prefix + payload."""
    payload_len = len(payload)
    prefix = _STRUCT.pack(_MAGIC, kind, payload_len, 0)[:_CRC_PREFIX_SIZE]
    crc = zlib.crc32(prefix)
    if payload:
        crc = zlib.crc32(payload, crc)
    return _STRUCT.pack(_MAGIC, kind, payload_len, crc & 0xFFFFFFFF) + payload


def _unpack_frame(data: bytes | bytearray | memoryview) -> _Frame:
    """Validate header, length, and CRC, returning kind and payload."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("payload must be bytes-like")
    if isinstance(data, memoryview):
        if not data.c_contiguous:
            raise ValueError("encoded frame must be contiguous")
        data = data.cast("B")
    if len(data) < _HEADER_SIZE:
        raise ValueError("truncated frame header")
    magic, kind, payload_len, crc = _STRUCT.unpack_from(data, 0)
    if magic != _MAGIC:
        raise ValueError("bad frame magic/version")
    if kind not in (_KEY, _DIFF, _SAME):
        raise ValueError(f"unknown frame kind {kind}")
    remaining = len(data) - _HEADER_SIZE
    if payload_len != remaining:
        raise ValueError(
            f"payload length mismatch: header {payload_len}, actual {remaining}"
        )
    if kind == _SAME and payload_len != 0:
        raise ValueError("SAME frame must have an empty payload")
    if kind != _SAME and payload_len == 0:
        raise ValueError("compressed frame must have a non-empty payload")
    raw_payload = data[_HEADER_SIZE:]
    computed = zlib.crc32(data[:_CRC_PREFIX_SIZE])
    if payload_len:
        computed = zlib.crc32(raw_payload, computed)
    if (computed & 0xFFFFFFFF) != crc:
        raise ValueError("frame CRC-32 mismatch")
    return _Frame(kind, bytes(raw_payload))


class Encoder:
    """Stateful encoder for one capture block.

    The first frame of an encoder instance is encoded independently; each
    later frame references only the immediately preceding frame of the same
    instance. A new object must be used for each new capture block.

    Notes:
        * Dimensions are fixed at construction and must satisfy ``1 <= width,
          height <= MAX_DIMENSION`` and ``width * height <= MAX_PIXELS``.
        * ``encode`` expects a complete row-major BGRA8 byte buffer
          of exactly ``width * height * 4`` bytes; mismatched length raises
          ``ValueError`` and leaves the previous-frame state unchanged.
        * Encoded output is self-describing with a magic/version, kind,
          payload length, and CRC-32; identical frames are ``SAME`` frames of
          only the 13-byte header.

    Attributes:
        width (int): Frame width in pixels.
        height (int): Frame height in pixels.
    """

    def __init__(self, width: int, height: int) -> None:
        self._raw_size = _validate_dimensions(width, height)
        self.width = width
        self.height = height
        self._compressor = zstd.ZstdCompressor(level=_ZSTD_LEVEL)
        self._prev: bytes | None = None

    def encode(self, pixels: bytes) -> bytes:
        """Encode one complete BGRA8 frame.

        Args:
            pixels: Complete row-major BGRA8 bytes of length
                ``width * height * 4``.

        Returns:
            A self-contained encoded frame for this block.

        Raises:
            ValueError: If ``pixels`` is not bytes-like, has the wrong length,
                or has an unexpected byte layout for a view.
        """
        if not isinstance(pixels, (bytes, bytearray, memoryview)):
            raise ValueError("pixels must be bytes-like")
        size = memoryview(pixels).nbytes
        if size != self._raw_size:
            raise ValueError(
                f"pixels length {size} != expected {self._raw_size}"
            )
        current = pixels if type(pixels) is bytes else bytes(pixels)

        prev = self._prev
        if prev is None:
            compressed = self._compressor.compress(current)
            frame = _pack_frame(_KEY, compressed)
            self._prev = current
            return frame

        if current == prev:
            return _pack_frame(_SAME, b"")

        # raw_size is always a multiple of 4 for BGRA8; XOR as uint32.
        a = np.frombuffer(prev, dtype=np.uint32)
        b = np.frombuffer(current, dtype=np.uint32)
        diff = np.bitwise_xor(a, b).tobytes()
        compressed = self._compressor.compress(diff)
        frame = _pack_frame(_DIFF, compressed)
        self._prev = current
        return frame


class Decoder:
    """Stateful decoder for one capture block.

    Decodes frames produced by :class:`Encoder` with matching dimensions. The
    first frame of a block must be ``KEY``; later ``DIFF``/``SAME`` frames
    reference the most recently decoded frame. Failed decodes leave the
    previous-frame state unchanged.

    Notes:
        * Dimensions are validated and capped exactly like :class:`Encoder`
          to bound allocations from malformed inputs.
        * Any corrupt, truncated, length-mismatched, checksum-failed, or
          first-frame-inter-frame payload raises ``ValueError``. Decompression
          is bounded to the expected raw frame size and rejects zstd frames
          whose declared size or window exceeds that bound.

    Attributes:
        width (int): Frame width in pixels.
        height (int): Frame height in pixels.
    """

    def __init__(self, width: int, height: int) -> None:
        self._raw_size = _validate_dimensions(width, height)
        self.width = width
        self.height = height
        self._decompressor = zstd.ZstdDecompressor(
            max_window_size=max(self._raw_size, 1024)
        )
        self._prev: bytes | None = None

    def _decompress(self, payload: bytes) -> bytes:
        """Decompress a bounded zstd payload to exactly the frame size."""
        try:
            params = zstd.get_frame_parameters(payload)
        except zstd.ZstdError as exc:
            raise ValueError(f"malformed zstd header: {exc}") from exc
        if params.content_size not in (
            zstd.CONTENTSIZE_UNKNOWN,
            0,
        ) and params.content_size != self._raw_size:
            raise ValueError("zstd content size does not match frame dimensions")
        if params.window_size > max(self._raw_size, 1024):
            raise ValueError("zstd window size exceeds frame bound")
        if params.dict_id != 0:
            raise ValueError("unexpected zstd dictionary id")
        try:
            out = self._decompressor.decompress(
                payload, max_output_size=self._raw_size, allow_extra_data=False
            )
        except zstd.ZstdError as exc:
            raise ValueError(f"zstd decompression failed: {exc}") from exc
        if len(out) != self._raw_size:
            raise ValueError(
                f"decoded length {len(out)} != expected {self._raw_size}"
            )
        return out

    def decode(self, payload: bytes | bytearray | memoryview) -> bytes:
        """Decode one wire frame and return exact BGRA8 pixel bytes.

        Args:
            payload: Contiguous encoded frame produced by :class:`Encoder`.

        Returns:
            Row-major BGRA8 bytes of length ``width * height * 4``.

        Raises:
            ValueError: If the frame is corrupt, malformed, has invalid
                lengths or checksum, or references a missing prior frame.
        """
        frame = _unpack_frame(payload)
        if frame.kind == _SAME:
            if self._prev is None:
                raise ValueError("SAME frame without a prior decoded frame")
            return self._prev

        if frame.kind == _KEY:
            current = self._decompress(frame.payload)
            self._prev = current
            return current

        # DIFF
        if self._prev is None:
            raise ValueError("DIFF frame without a prior decoded frame")
        diff = self._decompress(frame.payload)
        prev_u32 = np.frombuffer(self._prev, dtype=np.uint32)
        diff_u32 = np.frombuffer(diff, dtype=np.uint32)
        current = np.bitwise_xor(prev_u32, diff_u32).tobytes()
        self._prev = current
        return current

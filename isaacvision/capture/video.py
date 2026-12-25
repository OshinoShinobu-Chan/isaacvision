"""HEVC NVENC hardware trial-capture frame codec.

This module provides a stateful, low-latency HEVC encoder/decoder pair for
capture blocks. Frames are exchanged as packed BGRA8 byte buffers in the
original row order (bottom-up for OpenGL) and encoded payloads are
Annex B HEVC bitstreams. PyAV (``av``) and ``numpy`` are optional runtime
dependencies and are imported lazily inside this module only.

Dimensions and padding:
    * ``width`` and ``height`` are fixed per object and must satisfy
      ``1 <= width, height <= MAX_DIMENSION`` and
      ``width * height <= MAX_PIXELS``.
    * NVENC HEVC requires even dimensions (and at least 130x34 pixels on the
      reference implementation). Odd or very small inputs are padded by edge
      replication before encoding and cropped back to the requested
      ``width x height`` on decode. The padding is not visible in decoded
      output, but it consumes a little bitrate.
    * Unsupported hardware sizes cause ``RuntimeError`` from construction;
      there is no silent software fallback.

Color and pixel format:
    * Input/output is packed BGRA8 (B, G, R, A byte order), row-major and
      exactly ``width * height * 4`` bytes.
    * NVENC encodes HEVC YUV 4:2:0 8-bit limited range, so compression is
      lossy, chroma is subsampled, and alpha is discarded (decoded alpha is
      normally 255). Byte-exact reconstruction is not guaranteed.

Performance and block semantics:
    * One ``Encoder`` owns one persistent NVENC codec context; it is not
      recreated per frame or per block. Each ``encode`` call returns exactly
      one Annex B packet with no B-frames and zero encoder delay (CBR,
      ``zerolatency``, ``tune=ull``).
    * The first frame of an ``Encoder`` is a forced IDR keyframe carrying
      VPS/SPS/PPS parameter sets. ``restart()`` only marks the next frame as
      another self-contained IDR keyframe with parameter sets; the same
      encoder context is reused for the new block.
    * ``Decoder`` uses software HEVC decoding via PyAV. A payload containing
      VPS/SPS/PPS restarts decoder state, so the first frame of any block can
      be decoded by a fresh decoder. Payloads without parameter sets require
      a previously decoded reference frame in the same block.
    * Encoder and decoder instances are not thread-safe and must be used by
      one caller at a time.
    * No extra checksum is added to the Annex B payload. FFmpeg rejects
      malformed/truncated data or reports corrupt frames in normal cases, and
      this module raises instead of returning placeholder frames; however
      FFmpeg's HEVC error concealment may still reconstruct some damaged
      inter slices without setting the corrupt flag.
"""

from __future__ import annotations

from fractions import Fraction

__all__ = [
    "Encoder",
    "Decoder",
    "encoder_info",
    "DEFAULT_BITRATE",
    "MAX_DIMENSION",
    "MAX_PIXELS",
]

#: Default target bitrate for :class:`Encoder`, in bits per second.
DEFAULT_BITRATE = 18_000_000
#: Largest accepted single-frame edge, in pixels.
MAX_DIMENSION = 8192
#: Largest accepted total pixels per frame (BGRA uses 4 bytes each).
MAX_PIXELS = 33_554_432

# NVENC HEVC rejects widths below 129 and heights below 33 on the reference
# GPU; even alignment gives these minimum padded dimensions.
_MIN_WIDTH = 130
_MIN_HEIGHT = 34
_TIME_BASE = Fraction(1, 30)
_GOP_SIZE = 60

_VPS = 32
_SPS = 33
_PPS = 34
_PARAMETER_SET_TYPES = frozenset((_VPS, _SPS, _PPS))
_IDR_TYPES = frozenset((19, 20))  # IDR_W_RADL, IDR_N_LP


def _load_dependencies():
    """Import optional runtime dependencies and return ``(av, numpy)``.

    Raises:
        RuntimeError: If PyAV or numpy is not installed.
    """
    try:
        import av
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "isaacvision.capture.video requires the optional 'av' (PyAV) "
            "and 'numpy' packages"
        ) from exc
    return av, np


def encoder_info() -> dict:
    """Describe the configured HEVC encoder and loaded libraries for diagnostics."""
    av, _ = _load_dependencies()
    return {
        "encoder": "hevc_nvenc", "pyav": av.__version__,
        "libavcodec": av.library_versions["libavcodec"], "bitrate": DEFAULT_BITRATE,
        "format": "yuv420p", "alpha": "discarded", "nominal_hz": _TIME_BASE.denominator,
    }


def _validate_dimensions(width: int, height: int) -> None:
    """Validate public frame dimensions.

    Raises:
        ValueError: If a dimension is not a positive non-bool int, exceeds
            ``MAX_DIMENSION``, or the frame exceeds ``MAX_PIXELS``.
    """
    for name, value in (("width", width), ("height", height)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
        if value > MAX_DIMENSION:
            raise ValueError(f"{name} exceeds MAX_DIMENSION={MAX_DIMENSION}")
    if width * height > MAX_PIXELS:
        raise ValueError(f"frame pixels exceed MAX_PIXELS={MAX_PIXELS}")


def _padded_dimensions(width: int, height: int) -> tuple[int, int]:
    """Return even, NVENC-safe dimensions that contain ``width x height``."""
    padded_width = max(width + (width & 1), _MIN_WIDTH)
    padded_height = max(height + (height & 1), _MIN_HEIGHT)
    return padded_width, padded_height


def _annexb_nal_types(payload: bytes) -> list[int]:
    """Return HEVC NAL unit types in an Annex B byte stream.

    Raises:
        ValueError: If the payload is empty, does not start with an Annex B
            start code, or ends before a NAL unit header.
    """
    if not (
        payload.startswith(b"\x00\x00\x01")
        or payload.startswith(b"\x00\x00\x00\x01")
    ):
        raise ValueError("payload is not an Annex B HEVC bitstream")
    types: list[int] = []
    pos = 0
    size = len(payload)
    while True:
        index = payload.find(b"\x00\x00\x01", pos)
        if index < 0:
            break
        header = index + 3
        if header >= size:
            raise ValueError("truncated Annex B NAL unit header")
        types.append((payload[header] >> 1) & 0x3F)
        pos = header + 1
    if not types:
        raise ValueError("Annex B payload contains no NAL units")
    return types


class Encoder:
    """Persistent HEVC NVENC encoder for capture blocks.

    Encodes packed BGRA8 frames into Annex B HEVC packets, one packet per
    ``encode`` call. The underlying NVENC codec context is created once at
    construction and reused for every frame and every block; ``restart()``
    only forces the next frame to be an independent IDR keyframe with
    parameter sets.

    Notes:
        * ``width`` and ``height`` must satisfy the module dimension limits;
          odd or tiny sizes are padded internally and cropped back by a
          matching :class:`Decoder`.
        * ``encode`` expects bytes-like input of exactly ``width * height *
          4`` bytes in BGRA8 order; invalid input raises
          ``ValueError`` without consuming a frame or changing ``restart``
          state.
        * Each successful call returns exactly one non-empty Annex B packet.
          The first frame and the first frame after ``restart()`` are forced
          IDR keyframes containing VPS/SPS/PPS. Subsequent frames are
          low-delay P-frames with no B-frames.
        * Construction raises ``RuntimeError`` if PyAV/numpy is missing or
          the ``hevc_nvenc`` encoder cannot be opened (for example, no NVIDIA
          GPU/NVENC); no software fallback is attempted.
        * Instances are stateful and not thread-safe.

    Attributes:
        width (int): Input/output frame width in pixels.
        height (int): Input/output frame height in pixels.
        bitrate (int): Target bitrate in bits per second.
    """

    def __init__(
        self, width: int, height: int, bitrate: int = DEFAULT_BITRATE
    ) -> None:
        _validate_dimensions(width, height)
        if type(bitrate) is not int or bitrate <= 0:
            raise ValueError(f"bitrate must be a positive int, got {bitrate!r}")

        self.width = width
        self.height = height
        self.bitrate = bitrate
        self._pad_width, self._pad_height = _padded_dimensions(width, height)
        self._raw_size = width * height * 4

        av, np = _load_dependencies()
        self._av = av
        self._np = np
        self._padded = None
        if self._pad_width != width or self._pad_height != height:
            self._padded = np.empty((self._pad_height, self._pad_width, 4), dtype=np.uint8)

        try:
            ctx = av.CodecContext.create("hevc_nvenc", "w")
            ctx.width = self._pad_width
            ctx.height = self._pad_height
            ctx.pix_fmt = "bgra"
            ctx.time_base = _TIME_BASE
            ctx.framerate = 1 / _TIME_BASE
            ctx.bit_rate = bitrate
            ctx.max_b_frames = 0
            ctx.gop_size = _GOP_SIZE
            ctx.options = {
                "preset": "p4",
                "tune": "ull",
                "rc": "cbr",
                "zerolatency": "1",
                "delay": "0",
                "bf": "0",
                "b_ref_mode": "disabled",
                "forced-idr": "1",
                "no-scenecut": "1",
                "maxrate": str(bitrate),
                "bufsize": str(bitrate),
            }
            ctx.open()
        except Exception as exc:
            raise RuntimeError(
                f"failed to open hevc_nvenc encoder: {exc}"
            ) from exc

        self._ctx = ctx
        self._pts = 0
        self._force_key = True

    def restart(self) -> None:
        """Mark the next encoded frame as a new independent block keyframe.

        The next ``encode`` call forces an IDR frame with VPS/SPS/PPS
        parameter sets. The existing NVENC context is reused; no new encoder
        is created. Calling this more than once before ``encode`` has the
        same effect as calling it once.
        """
        self._force_key = True

    def encode(self, pixels: bytes) -> bytes:
        """Encode one complete BGRA8 frame into one Annex B HEVC packet.

        Args:
            pixels: Complete row-major BGRA8 bytes-like buffer of
                length ``width * height * 4``.

        Returns:
            A non-empty Annex B HEVC packet. If this is the first frame of a
            block, the packet is an IDR keyframe and includes VPS/SPS/PPS.

        Raises:
            ValueError: If ``pixels`` is not bytes-like or has the wrong
                length.
            RuntimeError: If the encoder fails or does not produce exactly
                one valid packet for the frame.
        """
        if not isinstance(pixels, (bytes, bytearray, memoryview)):
            raise ValueError("pixels must be bytes-like")
        size = memoryview(pixels).nbytes
        if size != self._raw_size:
            raise ValueError(
                f"pixels length {size} != expected {self._raw_size}"
            )
        raw = pixels if type(pixels) is bytes else bytes(pixels)

        np = self._np
        av = self._av
        try:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(
                self.height, self.width, 4
            )
            if self._padded is not None:
                padded = self._padded
                padded[:self.height, :self.width] = arr
                padded[:self.height, self.width:] = arr[:, -1:]
                padded[self.height:] = padded[self.height-1:self.height]
                arr = padded
            # The frame owns a reference to this buffer during synchronous
            # encoding. No B frames or delayed input are permitted below.
            frame = av.VideoFrame.from_numpy_buffer(arr, format="bgra")
        except Exception as exc:
            raise ValueError(f"cannot build BGRA video frame: {exc}") from exc

        frame.pts = self._pts
        frame.time_base = _TIME_BASE
        force_key = self._force_key
        if force_key:
            # PyAV exposes PictureType.I as integer 1; forced-idr=1 makes
            # the encoder emit an IDR access unit with parameter sets.
            frame.pict_type = 1

        try:
            packets = self._ctx.encode(frame)
        except Exception as exc:
            raise RuntimeError(f"hevc_nvenc encode failed: {exc}") from exc
        if len(packets) != 1:
            raise RuntimeError(
                f"hevc_nvenc returned {len(packets)} packets for one frame; "
                "expected exactly 1"
            )
        if packets[0].pts != self._pts:
            raise RuntimeError("unexpected HEVC packet PTS; frame association rejected")
        payload = bytes(packets[0])
        if not payload:
            raise RuntimeError("hevc_nvenc returned an empty packet")

        if force_key:
            try:
                nal_types = _annexb_nal_types(payload)
            except ValueError as exc:
                raise RuntimeError(
                    f"hevc_nvenc produced an invalid Annex B keyframe: {exc}"
                ) from exc
            if not _PARAMETER_SET_TYPES.issubset(nal_types):
                raise RuntimeError(
                    "hevc_nvenc keyframe payload is missing VPS/SPS/PPS"
                )
            if not _IDR_TYPES.intersection(nal_types):
                raise RuntimeError(
                    "hevc_nvenc did not produce an IDR keyframe"
                )

        self._pts += 1
        self._force_key = False
        return payload


class Decoder:
    """Software HEVC decoder for payloads produced by :class:`Encoder`.

    Decodes one Annex B HEVC packet per ``decode`` call into packed BGRA8
    bytes with the requested dimensions and orientation. A payload containing
    VPS/SPS/PPS parameter sets is treated as a fresh independent block start
    and resets the underlying decoder; later payloads in the block reference
    that keyframe.

    Notes:
        * Dimensions are validated and padded exactly like :class:`Encoder`;
          decoded frames are cropped back to ``width x height``.
        * The first payload given to a fresh decoder must contain VPS/SPS/PPS
          (a self-contained keyframe). Inter-frame payloads without a prior
          reference frame raise ``ValueError``.
        * Empty, non-Annex-B, malformed, decoder-rejected, corrupt-flagged, or
          wrong-dimension payloads raise ``ValueError``; no placeholder frame
          is returned. Decoder state is reset after a failure so a new block
          keyframe can be decoded cleanly.
        * Software decoding uses PyAV; construction raises ``RuntimeError`` if
          PyAV/numpy is missing or the HEVC decoder cannot be opened.
        * Instances are stateful and not thread-safe.

    Attributes:
        width (int): Output frame width in pixels.
        height (int): Output frame height in pixels.
    """

    def __init__(self, width: int, height: int) -> None:
        _validate_dimensions(width, height)
        self.width = width
        self.height = height
        self._pad_width, self._pad_height = _padded_dimensions(width, height)
        self._raw_size = width * height * 4

        av, np = _load_dependencies()
        self._av = av
        self._np = np
        self._ctx = self._create_decoder()
        self._has_frame = False

    def _create_decoder(self):
        """Create and open a fresh software HEVC decoder context."""
        av = self._av
        try:
            ctx = av.CodecContext.create("hevc", "r")
            ctx.options = {"err_detect": "explode"}
            ctx.open()
        except Exception as exc:
            raise RuntimeError(
                f"failed to open software HEVC decoder: {exc}"
            ) from exc
        return ctx

    def decode(self, payload: bytes) -> bytes:
        """Decode one Annex B HEVC packet into BGRA8 pixel bytes.

        Args:
            payload: Complete encoded packet produced by :class:`Encoder`.

        Returns:
            Row-major BGRA8 bytes of length ``width * height * 4``.
            The buffer is cropped to the configured dimensions and is not
            vertically flipped.

        Raises:
            ValueError: If ``payload`` is not bytes-like, malformed, not
                Annex B, has no usable reference frame, is rejected by the
                decoder, or decodes to a corrupt/wrong-size frame.
            RuntimeError: If the software decoder cannot be created.
        """
        try:
            return self._decode_packet(payload)
        except Exception:
            # The next key packet always opens a fresh context. Drop stale
            # references even if the failure preceded the call to FFmpeg.
            self._has_frame = False
            self._ctx = None
            raise

    def _decode_packet(self, payload: bytes) -> bytes:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ValueError("payload must be bytes-like")
        data = payload if type(payload) is bytes else bytes(payload)
        if not data:
            raise ValueError("payload must not be empty")

        nal_types = _annexb_nal_types(data)
        has_parameter_sets = _PARAMETER_SET_TYPES.issubset(nal_types)
        if has_parameter_sets:
            # Start of an independent block/sequence: drop the old DPB.
            self._ctx = self._create_decoder()
            self._has_frame = False
        elif not self._has_frame:
            raise ValueError(
                "payload has no VPS/SPS/PPS and decoder has no reference frame"
            )

        av = self._av
        np = self._np
        try:
            frames = self._ctx.decode(av.Packet(data))
        except Exception as exc:
            raise ValueError(f"HEVC decode failed: {exc}") from exc

        if len(frames) != 1:
            raise ValueError(
                f"HEVC decoder returned {len(frames)} frames for one payload; "
                "expected exactly 1"
            )

        frame = frames[0]
        if bool(getattr(frame, "is_corrupt", False)) or int(getattr(frame, "decode_error_flags", 0)) != 0:
            raise ValueError("HEVC decoder reported a corrupt frame")
        if frame.width != self._pad_width or frame.height != self._pad_height:
            raise ValueError(
                f"decoded frame size {frame.width}x{frame.height} != "
                f"expected {self._pad_width}x{self._pad_height}"
            )

        try:
            decoded = frame.to_ndarray(format="bgra")
        except Exception as exc:
            raise ValueError(f"cannot convert decoded frame to BGRA: {exc}") from exc
        if decoded.dtype != np.uint8 or decoded.shape != (
            self._pad_height,
            self._pad_width,
            4,
        ):
            raise ValueError(
                f"decoded BGRA buffer has unexpected shape/type: "
                f"{decoded.shape} {decoded.dtype}"
            )

        cropped = np.ascontiguousarray(
            decoded[: self.height, : self.width, :]
        )
        result = cropped.tobytes()
        if len(result) != self._raw_size:
            raise ValueError(
                f"decoded length {len(result)} != expected {self._raw_size}"
            )
        self._has_frame = True
        return result

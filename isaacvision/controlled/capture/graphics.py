"""Read the bounded Wine EGL command stream, separate from its reference pixels."""

from __future__ import annotations

import re
import struct
import subprocess
import sys
import time
from pathlib import Path

from .. import ROOT
from ..io import canonical, decode, digest, read
from . import display

PIXELS = 854 * 480 * 4
MAX_TRACE = 256 << 20


def build_layer(folder: Path, include: Path | None = None) -> str:
    """Compile the local recording layer and fingerprint the exact loaded code."""
    src = Path(__file__).parent / "native/present.c"
    if include is None:
        default = ROOT / "runs/controlled-tools/gl-headers"
        include = default if default.is_dir() else None
    elif not include.is_dir():
        raise ValueError("missing GL include directory")
    flags = ["-I", str(include.resolve())] if include else []
    output = folder / "libEGL.so.1"
    subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", "-O2", "-shared", "-fPIC",
                    "-Wl,-z,defs,-Bsymbolic-functions", *flags, str(src), "-ldl",
                    "-o", str(output)], check=True, timeout=30)
    return digest(read(output, 8 << 20))


def receive(folder: Path, observation: dict) -> tuple[bytes, bytes, int, int]:
    """Consume exactly one completed swap; a missed trigger is a failed capture."""
    token = observation.get("bind_token")
    if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{64}", token):
        raise ValueError("invalid bind token")
    path = folder / token
    until = time.monotonic() + 5
    while not path.exists():
        if (folder / "failure").exists():
            raise ValueError(read(folder / "failure", 2048).decode().strip())
        if time.monotonic() >= until:
            raise TimeoutError("no completed EGL swap for requested token")
        time.sleep(0.02)
    data = read(path, MAX_TRACE)
    path.unlink()
    end = len(data) - PIXELS - 12
    if end <= 80 or data[:68] != b"IVG1" + token.encode() or data[end:end+4] != b"F\0\0\0":
        raise ValueError("truncated or mismatched EGL capture")
    length, = struct.unpack_from("<I", data, end - 4)
    expected = {k: v for k, v in observation.items()
                if k not in ("bind_token", "binding", "gl_markers_logged")}
    if not 0 < length < 2**20 or end - 4 - length <= 76:
        raise ValueError("invalid swap observation size")
    actual = decode(data[end - 4 - length:end - 4])
    if canonical(actual) != canonical(expected):
        raise ValueError("observation differs from bytes read inside EGL swap")
    seq, = struct.unpack_from("<Q", data, 68)
    timestamp, = struct.unpack_from("<Q", data, end + 4)
    return data[-PIXELS:], data[:end - 4 - length], seq, timestamp


def records(data: bytes):
    """Decode IVG1. Never interpret bytes as addresses or load executable plugins."""
    pos = 0

    def take(n: int):
        nonlocal pos
        if n < 0 or pos + n > len(data):
            raise ValueError("truncated IVG1")
        pos += n
        return data[pos-n:pos]

    def nums(n=1):
        return struct.unpack(f"<{n}I", take(4*n))

    def word():
        return nums()[0]

    def identifier():
        n = word()
        if not 1 <= n <= 255:
            raise ValueError("invalid GLSL identifier length")
        name = take(n)
        if not re.fullmatch(rb"[a-zA-Z_][a-zA-Z_0-9]*", name):
            raise ValueError("invalid GLSL identifier")
        return name

    if len(data) > MAX_TRACE or take(4) != b"IVG1" or not re.fullmatch(rb"[0-9a-f]{64}", take(64)):
        raise ValueError("unknown or oversized draw stream")
    take(8)
    count = draws = texture_bytes = 0
    while pos < len(data):
        count += 1
        if count > 131072:
            raise ValueError("excessive draw stream")
        code = word()
        if code == ord("S"):
            yield "state", nums(18)
        elif code == ord("C"):
            yield "clear", (word(), *struct.unpack("<5f", take(20)))
        elif code == ord("T"):
            fields = nums(9)
            _, width, height, *_, saved = fields
            length = 4 * width * height
            texture_bytes += length
            if (not 0 < width <= 4096 or not 0 < height <= 4096 or saved > 1
                    or texture_bytes > MAX_TRACE):
                raise ValueError("invalid texture")
            yield "texture", (*fields[:-1], take(length) if saved else None)
        elif code == ord("P"):
            pid = word()
            shaders = []
            for _ in range(2):
                stage, size = nums(2)
                if not 1 <= size <= 262144:
                    raise ValueError("invalid shader size")
                shaders.append((stage, take(size)))
            size = word()
            if not 1 <= size <= 16:
                raise ValueError("invalid attribute count")
            attrs = [(word(), identifier()) for _ in range(size)]
            yield "program", (pid, shaders, attrs)
        elif code == ord("U"):
            yield "uniform", (*nums(2), identifier(), take(64))
        elif code == ord("D"):
            draws += 1
            pid, vertices = nums(2)
            if not 0 < vertices <= 393216 or vertices % 3 or draws > 16384:
                raise ValueError("invalid triangle count")
            arrays = {}
            while (a := word()) != 0xffffffff:
                dim, kind, norm = nums(3)
                if (a >= 16 or a in arrays or not 1 <= dim <= 4 or norm > 1
                        or kind not in (0x1406, 0x1401)):
                    raise ValueError("invalid vertex array")
                size = dim * (4 if kind == 0x1406 else 1)
                arrays[a] = (dim, kind, norm, take(vertices * size))
            if not arrays:
                raise ValueError("draw without arrays")
            yield "draw", (pid, vertices, arrays)
        else:
            raise ValueError(f"unknown command {code} at {pos-4}")
    if not draws:
        raise ValueError("no recorded triangles")


def replay(trace: bytes, game: Path, *, omit: tuple[int, int, int] | None = None,
           ranges: tuple[tuple[int, int, int], ...] = (),
           replace: tuple[int, int] | None = None) -> bytes:
    """Replay without passing a reference frame, game state, or a live game window.

    ``omit`` is a zero-based (draw, first triangle, count) range. ``replace``
    is a (draw, texture) substitution from the same snapshot for diagnostics.
    """
    args = [sys.executable, "-m", "isaacvision.controlled.replay.render", str(game.resolve())]
    if sum(bool(v) for v in (omit, ranges, replace)) > 1:
        raise ValueError("expected a single replay operation")
    if omit is not None:
        ranges = (omit,)
    if type(ranges) is not tuple or len(ranges) > 2048:
        raise ValueError("excessive or invalid ablation ranges")
    for span in ranges:
        if (type(span) is not tuple or len(span) != 3 or
                any(type(n) is not int or not 0 <= n <= 393216 for n in span) or not span[2]):
            raise ValueError("invalid ablation range")
        args.extend(["--omit", *map(str, span)])
    if replace is not None:
        if (type(replace) is not tuple or len(replace) != 2 or
                any(type(n) is not int or not 0 <= n < 65536 for n in replace)):
            raise ValueError("invalid texture substitution")
        args.extend(["--replace", *map(str, replace)])
    with display.server(display.mesa_environment()) as (_, env):
        result = subprocess.run(args, env=env, input=trace, capture_output=True, timeout=45, check=False,
                                cwd=ROOT)
    if result.returncode or len(result.stdout) != PIXELS:
        detail = result.stderr or (result.stdout if len(result.stdout) < 16384 else b"")
        raise ValueError(f"replay failed ({result.returncode}): "
                         + detail.decode(errors="replace").strip()[-420:])
    return result.stdout


def double_replay(trace: bytes, game: Path, reference: bytes) -> dict:
    """Two new processes and contexts. Pixel equality alone grants no training access."""
    hashes = []
    for _ in range(2):
        result = replay(trace, game)
        hashes.append(digest(result))
        if result != reference:
            different = sum(x != y for x, y in zip(result, reference, strict=True))
            raise ValueError(f"replay differs in {different} BGRA bytes")
    return {"passes": 2, "sha256": hashes, "training_eligible": False}

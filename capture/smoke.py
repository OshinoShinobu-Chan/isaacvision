"""Interactive Windows integration test with a synthetic OpenGL window.

Run from the project root with ``python -m capture.smoke`` on a local desktop.
Only the synthetic executable can load this separate test build of the add-on.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as wt
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
import zipfile

from capture.build import INSTALLER, SRC, dependencies, native
from isaacvision.capture.archive import read_block, verify
from isaacvision.capture.aspect import WINDOW_SIZES
from isaacvision.capture.bridge import Bridge
from isaacvision.capture.recorder import Recorder
from isaacvision.capture.setup import RESHADE_OPENGL_SHA256
from isaacvision.capture.trace import parse_trace
from isaacvision.capture.worker import run_worker


def check(root: Path, expected_size: tuple[int, int], *, wide: bool = False) -> None:
    import numpy as np

    report = verify(root / "runs")
    print(report)
    if report["errors"] or report["partial_blocks"]:
        raise RuntimeError("archive validation failed")
    summaries = sorted((root / "runs").glob("*/*/summary.json"))
    total_frames = 0
    for path in summaries:
        summary = json.loads(path.read_text("utf-8"))
        print({key: summary.get(key) for key in (
            "frames", "unmatched", "status", "mean_hz", "sample_hz", "no_trace",
            "submit_peak_us", "copy_peak_us", "native_session",
        )})
        if (summary["status"] != "game_end" or summary["frames"] < 2
                or summary["sealed_frames"] != summary["frames"] or summary["partial_blocks"]):
            raise RuntimeError(f"incomplete synthetic run: {path}")
        if wide:
            native = summary.get("native_session") or {}
            if (native.get("status") != 1
                    or native.get("width") != expected_size[0]
                    or native.get("height") != expected_size[1]):
                raise RuntimeError(
                    f"wide test did not recover native status 1 at "
                    f"{expected_size[0]}x{expected_size[1]}: {path}")
        total_frames += summary["frames"]
    if len(summaries) != 2 or report["frames"] != total_frames:
        raise RuntimeError("expected two complete runs with matching archive counts")
    traced = draws = 0
    phases = [0, 0, 0, 0]
    console = [0, 0, 0]
    for block in sorted((root / "runs").rglob("*.ivc")):
        for meta, pixels, trace in read_block(block):
            width, height = meta["width"], meta["height"]
            if (width, height) != expected_size:
                raise RuntimeError(
                    f"wrong frame size: {width}x{height}, expected {expected_size[0]}x{expected_size[1]}")
            if len(pixels) != width * height * 4:
                raise RuntimeError(f"wrong pixel buffer length: {len(pixels)}")

            def bgr(x, y):
                offset = ((height - y - 1) * width + x) * 4
                return pixels[offset:offset+3]

            for point, expected in (
                ((24, 24), (0, 0, 255)), ((width-24, 24), (0, 255, 0)),
                ((24, height-24), (255, 0, 0)), ((width-24, height-24), (0, 255, 255)),
            ):
                actual = bgr(*point)
                if max(abs(a - b) for a, b in zip(actual, expected)) > 25:
                    raise RuntimeError(f"wrong corner color: {point}, {actual}, {expected}")
            # The entire badge rectangle is a flat, independently known color.
            # Never mask the area in capture or in the decoder.
            image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)
            area = image[-56:, width//2-128:width//2+128, :3]
            if np.max(np.abs(area.astype(np.int16) - (23, 17, 14))) > 14:
                raise RuntimeError(f"unexpected pixels in the HUD area on frame {meta['present_seq']}")
            index = sum((bgr(108 + 16 * i, 72)[1] > 128) << i for i in range(16))
            if index != meta["observation"]["game_frame"]:
                raise RuntimeError(f"mismatched log and image: {index} vs {meta}")
            count = parse_trace(trace)["draw_count"] if trace else 0
            # Four corners, one moving rectangle and 16 frame-ID bits.
            if count != 21:
                raise RuntimeError(f"frame {meta['present_seq']}: expected 21 draws, got {count}")
            draws += count
            traced += 1
            phases[index >> 14] += 1
            if index >= 0xc000:
                console[(index >> 12) - 12] += 1
    print("Frames before console / open or unavailable / after recovery:", console)
    if console[1] or min(console[0], console[2]) < 2:
        raise RuntimeError("unexpected frames across the console pause")
    if wide:
        print("Frames before / during 4:3 / after recovery / second game:", phases)
        before, invalid, after, second = phases
        if invalid or min(before, after, second) < 2:
            raise RuntimeError("unexpected frames across the aspect pause")
    print(f"Checked {expected_size[0]}x{expected_size[1]}, HUD exclusion, pixel IDs and corner colors "
          f"on {report['frames']} frames; "
          f"{traced} traces, {draws} draw calls.")
    if traced != report["frames"]:
        raise RuntimeError("unexpected synthetic draw traces")


def run(cache: Path, codec: str, wide: str | None = None, hidden: bool = False) -> None:
    dependencies(cache)
    with tempfile.TemporaryDirectory(prefix="gl-", dir=cache) as folder:
        _exercise(cache, Path(folder), codec, wide, hidden)


def _record(pid: int, exe: Path, root: Path, log: Path, codec: str, hidden: bool,
            window_size: str) -> None:
    recorder = Recorder(root, log, codec, {"synthetic": True})
    run_worker(Bridge(pid, exe), recorder, game=exe.parent if hidden else None,
               window_size=window_size)


def _exercise(cache: Path, dest: Path, codec: str, wide: str | None, hidden: bool) -> None:
    expected_size = WINDOW_SIZES[wide or "keep"] or (854, 480)
    print(f"Synthetic directory: {dest}", flush=True)
    native(cache, dest, True)
    with zipfile.ZipFile(cache / INSTALLER) as installer:
        dll = installer.read("ReShade32.dll")
    if hashlib.sha256(dll).hexdigest().upper() != RESHADE_OPENGL_SHA256:
        raise ValueError("unexpected test DLL")
    (dest / "opengl32.dll").write_bytes(dll)
    shutil.copy2(SRC / "ReShade.ini", dest)
    root = dest / "local/IsaacVision/TestCapture"
    root.mkdir(parents=True)
    log = dest / "log.txt"
    (root / "logpath.txt").write_text(str(log), "utf-8")
    if hidden:
        # During warmup the badge must report the disabled fixture. The
        # synthetic target then emits valid observations, like a menu toggle.
        mod = dest / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        (mod / "main.lua").touch()
        (mod / "disable.it").touch()
    exe = dest / "iv-smoke.exe"
    base = "Local\\IsaacVision.Smoke." + uuid.uuid4().hex
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateEventW.argtypes = (ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR)
    k.CreateEventW.restype = wt.HANDLE
    k.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    k.CloseHandle.argtypes = (wt.HANDLE,)
    ready = k.CreateEventW(None, True, False, base)
    if not ready:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        env = dict(os.environ, LOCALAPPDATA=str(dest / "local"), IV_SMOKE_READY=base)
        args = [exe] + ([f"--wide={wide}"] if wide else []) + (["--hidden"] if hidden else [])
        child = subprocess.Popen(args, cwd=dest, env=env)
        try:
            if k.WaitForSingleObject(ready, 8000) != 0:
                raise RuntimeError("test add-on did not start within 8 seconds")
            worker = multiprocessing.get_context("spawn").Process(
                target=_record,
                args=(child.pid, exe, root, log, codec, hidden, wide or "keep"))
            worker.start()
            try:
                worker.join(30)
                if worker.is_alive():
                    raise TimeoutError("synthetic recorder exceeded 30 seconds")
                if worker.exitcode:
                    raise RuntimeError(f"synthetic recorder exited with {worker.exitcode}")
            finally:
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
                worker.close()
            if child.wait(timeout=5) != 0:
                raise RuntimeError(f"synthetic target exited with {child.returncode}")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
    finally:
        k.CloseHandle(ready)
    if hidden and not (mod / "disable.it").exists():
        raise RuntimeError("disabled marker was modified")
    check(root, expected_size, wide=bool(wide))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=("lossless", "hevc"), default="hevc")
    parser.add_argument(
        "--wide", nargs="?", const="854x480", choices=[k for k, v in WINDOW_SIZES.items() if v],
        help="Test ultrawide -> worker preset (default 854x480) -> 4:3 pause -> recovery",
    )
    parser.add_argument("--hidden", action="store_true", help="Synthetic test only: no focus change")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "opencode/ivcapture-build")
    args = parser.parse_args()
    run(args.cache, args.codec, args.wide, args.hidden)

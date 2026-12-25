"""Read the bounded Win32 shared ring from the game's ReShade add-on.

Only one reader is supported. The producer publishes a slot with an interlocked
store after successful presentation and a signalled GPU fence. Aligned state
words are read and released in program order on Windows x64.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
from ctypes import wintypes as wt
from pathlib import Path

COUNT = 4
HEADER = 4096
MAX_PIXELS_BYTES = 32 << 20
MAX_TRACE = 256 << 10
STRIDE = MAX_PIXELS_BYTES + MAX_TRACE + HEADER
SIZE = HEADER + COUNT * STRIDE
SLOT = struct.Struct("<IIQQqqIIIIII")
WRONG_ASPECT = 7
CONSOLE_OPEN = 8
CONSOLE_UNAVAILABLE = 9
STATUS = {
    0: "等待游戏初始化",
    1: "",
    2: "疑似叠加层，采集已暂停。请在助手主界面确认",
    3: "无法打开游戏日志",
    4: "OpenGL 缺少异步回读支持",
    5: "画面尺寸不支持，请尝试普通窗口",
    6: "显卡回读失败",
    WRONG_ASPECT: "画面比例不符，采集已暂停。请调至 16:9，或在助手选择窗口尺寸后重新启动。",
    CONSOLE_OPEN: "控制台已打开，采集暂停。关闭控制台后自动继续。",
    CONSOLE_UNAVAILABLE: "无法确认控制台状态，采集暂停。若持续出现，请检查游戏版本和采集插件。",
}
OVERLAYS = {1: "Steam", 2: "Discord", 4: "RTSS", 8: "NVIDIA"}


def overlay_names(mask: int) -> list[str]:
    """Names of loaded components, without asserting that an overlay was visible."""
    return [name for bit, name in OVERLAYS.items() if mask & bit]


def unpack_frame(buffer: mmap.mmap, pos: int, freq: int) -> tuple[dict, bytes, bytes]:
    """Copy one ready slot; never expose borrowed memory to the encoder."""
    state, flags, seq, qpc, before, end, w, h, size, trace, submit, copy = SLOT.unpack_from(buffer, pos)
    if (state != 2 or flags or not seq or not freq or not w or not h
            or size != w * h * 4 or size > MAX_PIXELS_BYTES or trace > MAX_TRACE
            or before < 0 or end < before or pos + SLOT.size + size + trace > len(buffer)):
        raise ValueError("invalid add-on frame")
    start = pos + SLOT.size
    meta = {
        "present_seq": seq, "timestamp_ns": qpc * 1_000_000_000 // freq,
        "width": w, "height": h, "source": "OpenGL/BGRA8/bottom-up",
        "log_begin": before, "log_end": end, "submit_us": submit, "copy_us": copy,
    }
    return meta, buffer[start:start + size], buffer[start + size:start + size + trace]


class Bridge:
    """Consume diagnostic pixels from one local game instance.

    Notes:
        Single consumer on Windows x64. The parent executable and protocol are
        checked before the reader requests frames. Always close the bridge.

    Attributes:
        pid (int): Positive process identifier of the presenting application.
    """

    def __init__(self, pid: int, expected_exe: Path):
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8 or not 0 < pid < 2**32:
            raise RuntimeError("需要 Windows x64 和有效的游戏进程")
        self.pid = pid
        k = self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
        k.OpenProcess.restype = wt.HANDLE
        k.QueryFullProcessImageNameW.argtypes = (wt.HANDLE, wt.DWORD, wt.LPWSTR, wt.LPDWORD)
        k.CloseHandle.argtypes = (wt.HANDLE,)
        k.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
        k.GetTickCount.restype = wt.DWORD
        k.OpenFileMappingW.argtypes = (wt.DWORD, wt.BOOL, wt.LPCWSTR)
        k.OpenFileMappingW.restype = wt.HANDLE
        k.OpenEventW.argtypes = (wt.DWORD, wt.BOOL, wt.LPCWSTR)
        k.OpenEventW.restype = wt.HANDLE
        self._game = k.OpenProcess(0x101000, False, pid)  # synchronize, query limited info
        if not self._game:
            raise ctypes.WinError(ctypes.get_last_error())
        self._buf = None
        self._ready = None
        try:
            path = ctypes.create_unicode_buffer(32768)
            length = wt.DWORD(len(path))
            if not k.QueryFullProcessImageNameW(self._game, 0, path, ctypes.byref(length)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not expected_exe.samefile(path.value):
                raise ValueError("启动来源与安装记录不一致")
            name = rf"Local\IsaacVision.Test.v4.{pid}"
            handle = k.OpenFileMappingW(6, False, name)
            if not handle:
                error = ctypes.get_last_error()
                if error == 2:  # Older add-ons open a different mapping.
                    raise RuntimeError("未找到新版采集通道。请退出游戏，在助手中点击「更新采集插件」。")
                raise ctypes.WinError(error)
            try:
                self._buf = mmap.mmap(-1, SIZE, tagname=name, access=mmap.ACCESS_WRITE)
            finally:
                k.CloseHandle(handle)
            if struct.unpack_from("<8sII", self._buf) != (b"IVCAP04\0", COUNT, STRIDE):
                raise ValueError("采集组件版本不匹配")
            self._frequency = struct.unpack_from("<Q", self._buf, 48)[0]
            if self._frequency == 0:
                raise ValueError("无效的单调时钟频率")
            self._ready = k.OpenEventW(0x100000, False, rf"Local\IsaacVision.Ready.v4.{pid}")
            if not self._ready:
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            if self._buf is not None:
                self._buf.close()
                self._buf = None
            self.close()
            raise

    def request(self, hz: int) -> None:
        if hz not in (0, 15, 20, 30, 60):
            raise ValueError("invalid sample rate")
        struct.pack_into("<I", self._buf, 24, self._k.GetTickCount())
        struct.pack_into("<I", self._buf, 16, hz)

    def display(self, word: int) -> None:
        """Publish one aligned display word outside all frame and trace slots."""
        struct.pack_into("<I", self._buf, 104, word)

    def game_window(self) -> int:
        """Return the presenting add-on's HWND, or zero between windows."""
        return struct.unpack_from("<I", self._buf, 108)[0]

    def stats(self) -> dict:
        drops, status, focus, seq, _, end, last, peak, failed = struct.unpack_from(
            "<IIIQQqIII", self._buf, 28
        )
        dimensions, seen, approved = struct.unpack_from("<QII", self._buf, 88)
        w, h = dimensions & 0xFFFFFFFF, dimensions >> 32
        return dict(drops=drops, status=status, foreground=bool(focus), presents=seq,
                    log_end=end, last_us=last, peak_us=peak, failed_swaps=failed,
                    width=w, height=h, overlay_seen=seen, overlay_approved=approved,
                    overlay_modules=overlay_names(seen), overlay_pending=overlay_names(seen & ~approved))

    def approve_overlays(self, mask: int) -> None:
        """Authorize only the specific modules named in this game's GUI prompt."""
        seen, approved = struct.unpack_from("<II", self._buf, 96)
        if not mask or mask & ~sum(OVERLAYS) or mask & ~seen:
            raise ValueError("未知或未检测到的叠加层组件")
        struct.pack_into("<I", self._buf, 100, approved | mask)

    def alive(self) -> bool:
        return not self._buf[20] and self._k.WaitForSingleObject(self._game, 0) == 258

    def wait(self) -> None:
        """Sleep until publication, with a short timeout for heartbeat and tray changes."""
        if self._k.WaitForSingleObject(self._ready, 50) not in (0, 258):
            raise ctypes.WinError(ctypes.get_last_error())

    def take(self) -> tuple[dict, bytes, bytes] | None:
        # Producer retires at most one slot per swap, in presentation order.
        # Snapshot the high water mark before scanning to avoid skipping a slot
        # retired during this scan.
        ceiling = struct.unpack_from("<Q", self._buf, 80)[0]
        ready = []
        for index in range(COUNT):
            pos = HEADER + index * STRIDE
            if self._buf[pos] == 2:
                seq = struct.unpack_from("<Q", self._buf, pos + 8)[0]
                if seq <= ceiling:
                    ready.append((seq, pos))
        if not ready:
            return None
        _, pos = min(ready)
        try:
            return unpack_frame(self._buf, pos, self._frequency)
        finally:
            struct.pack_into("<I", self._buf, pos, 0)

    def close(self) -> None:
        if self._buf is not None:
            struct.pack_into("<I", self._buf, 20, 1)
            self._buf.close()
            self._buf = None
        if self._game:
            self._k.CloseHandle(self._game)
            self._game = None
        if self._ready:
            self._k.CloseHandle(self._ready)
            self._ready = None

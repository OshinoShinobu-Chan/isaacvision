"""One live Windows event per overlay warning. No reusable approval on disk."""

from __future__ import annotations

import _winapi as win
from contextlib import contextmanager
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from . import MAX_STATUS_BYTES
from .bridge import OVERLAYS


def _prefix(root: Path) -> str:
    key = hashlib.sha256(os.path.normcase(str(root.resolve())).encode()).hexdigest()
    return rf"Local\IsaacVision.{key}."


def _read_snapshot(path: Path) -> dict:
    """Allow atomic replacement by the writer even during a GUI refresh."""
    handle = win.CreateFile(str(path), win.GENERIC_READ,
                            7, 0, win.OPEN_EXISTING, 0, 0)  # share read/write/delete
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        win.CloseHandle(handle)
        raise
    with os.fdopen(fd, "rb") as stream:
        payload = stream.read(MAX_STATUS_BYTES + 1)
        if len(payload) > MAX_STATUS_BYTES:
            raise ValueError("采集状态文件过大")
        data = json.loads(payload)
    if not isinstance(data, dict) or not isinstance(data.get("status"), str):
        raise ValueError("无效的采集状态")
    return data


def read_status(root: Path) -> dict:
    """Read the newest complete snapshot, including while status.json is locked."""
    available = []
    for name in ("status.json", "status.fallback.json"):
        path = root / name
        try:
            available.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, path in sorted(available, key=lambda item: item[0], reverse=True):
        try:
            return _read_snapshot(path)
        except (OSError, ValueError):
            continue
    raise FileNotFoundError("暂无可读取的采集状态")


def _signal(name: str, *, send: bool = False) -> bool:
    try:
        handle = win.OpenEventW(2 if send else win.SYNCHRONIZE, False, name)
        if not handle:
            return False
        try:
            if send:
                win.SetEvent(handle)
            return True
        finally:
            win.CloseHandle(handle)
    except OSError:
        return False


@contextmanager
def assistant_open(root: Path):
    handle = win.CreateEventW(0, True, False, _prefix(root) + "assistant")
    try:
        yield
    finally:
        win.CloseHandle(handle)


def show_assistant(root: Path) -> None:
    """For direct Steam launches, open the installed GUI once per new warning."""
    if not getattr(sys, "frozen", False) or _signal(_prefix(root) + "assistant"):
        return
    startup = subprocess.STARTUPINFO()
    startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 4  # SW_SHOWNOACTIVATE
    try:
        subprocess.Popen([sys.executable], cwd=root.parent, startupinfo=startup)
    except OSError:
        pass  # Stay paused. Opening this copy manually still works.


def _name(root: Path, token: str, mask: int) -> str:
    return f"{_prefix(root)}overlay.{token}.{mask}"


class Pending:
    """Hold a one-time approval request for the current game's pending modules.

    Notes:
        Only the worker owns the event. Close it when the set changes or the
        session ends. A stale status file alone cannot authorize another prompt.

    Attributes:
        token (str): Fresh 32-digit hexadecimal request ID, fixed until close.
        mask (int): Nonzero union of the detected, unapproved module bits.
    """

    def __init__(self, root: Path, mask: int):
        if not mask or mask & ~sum(OVERLAYS):
            raise ValueError("未知的叠加层组件")
        self.mask = mask
        self.token = uuid.uuid4().hex
        self._handle = win.CreateEventW(0, True, False, _name(root, self.token, mask))
        if not self._handle:
            raise OSError("无法建立叠加层确认通道")

    def confirmed(self) -> bool:
        return self._handle is not None and win.WaitForSingleObject(self._handle, 0) == win.WAIT_OBJECT_0

    def close(self) -> None:
        if self._handle is not None:
            win.CloseHandle(self._handle)
            self._handle = None


def current(root: Path, status: dict) -> tuple[str, int] | None:
    """Read only the mask bound to a live event, never trust saved display text."""
    token, native = status.get("overlay_token"), status.get("native")
    if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token) or not isinstance(native, dict):
        return None
    seen, approved = native.get("overlay_seen"), native.get("overlay_approved")
    if type(seen) is not int or type(approved) is not int or seen & ~sum(OVERLAYS) or approved & ~seen:
        return None
    missing = seen & ~approved
    if missing and _signal(_name(root, token, missing)):
        return token, missing
    return None


def confirm(root: Path, displayed: tuple[str, int]) -> bool:
    try:
        if current(root, read_status(root)) != displayed:
            return False
        return _signal(_name(root, *displayed), send=True)
    except (OSError, ValueError):
        return False

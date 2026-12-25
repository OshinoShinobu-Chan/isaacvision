"""One asynchronous Win32 resize of the verified game's presenting window."""

import ctypes as ct
from ctypes import wintypes as wt
from functools import cache

from .aspect import WINDOW_SIZES

_WS_CAPTION, _WS_CHILD, _WS_POPUP = 0x00C00000, 0x40000000, 0x80000000
_SWP_NOZORDER, _SWP_NOACTIVATE, _SWP_ASYNCWINDOWPOS = 0x0004, 0x0010, 0x4000


class _MonitorInfo(ct.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT),
                ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]


@cache
def _user32():
    u = ct.WinDLL("user32", use_last_error=True)
    u.GetWindowThreadProcessId.argtypes = (wt.HWND, wt.LPDWORD)
    u.GetWindowThreadProcessId.restype = wt.DWORD
    u.GetAncestor.argtypes = u.GetWindow.argtypes = (wt.HWND, wt.UINT)
    u.GetAncestor.restype = u.GetWindow.restype = wt.HWND
    u.GetWindowLongPtrW.argtypes = (wt.HWND, ct.c_int)
    u.GetWindowLongPtrW.restype = ct.c_ssize_t
    u.IsIconic.argtypes = u.IsZoomed.argtypes = (wt.HWND,)
    u.GetWindowRect.argtypes = u.GetClientRect.argtypes = (wt.HWND, wt.LPRECT)
    u.MonitorFromWindow.argtypes = (wt.HWND, wt.DWORD)
    u.MonitorFromWindow.restype = wt.HANDLE
    u.GetMonitorInfoW.argtypes = (wt.HANDLE, ct.POINTER(_MonitorInfo))
    u.SetWindowPos.argtypes = (wt.HWND, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT)
    try:
        u.GetWindowDpiAwarenessContext.argtypes = (wt.HWND,)
        u.GetWindowDpiAwarenessContext.restype = ct.c_void_p
        u.SetThreadDpiAwarenessContext.argtypes = (ct.c_void_p,)
        u.SetThreadDpiAwarenessContext.restype = ct.c_void_p
    except AttributeError as exc:
        raise OSError("调整窗口需要 Windows 10 1607 或更新版本。") from exc
    return u


def _check_owner(u, hwnd: int, pid: int) -> None:
    owner = wt.DWORD()
    if not u.GetWindowThreadProcessId(hwnd, ct.byref(owner)) or owner.value != pid:
        raise OSError("游戏窗口已关闭或不属于本次游戏进程。")


def _placement(u, hwnd: int, width: int, height: int) -> tuple[int, int, int, int]:
    # GA_ROOT, GW_OWNER, GWL_STYLE. Never restyle a fullscreen or owned window.
    if u.GetAncestor(hwnd, 2) != hwnd or u.GetWindow(hwnd, 4):
        raise OSError("只能调整独立的游戏主窗口。")
    style = u.GetWindowLongPtrW(hwnd, -16)
    if (style & (_WS_CHILD | _WS_POPUP) or style & _WS_CAPTION != _WS_CAPTION
            or u.IsIconic(hwnd) or u.IsZoomed(hwnd)):
        raise OSError("请切换到普通窗口，取消最大化后重新启动游戏。")

    outer, client = wt.RECT(), wt.RECT()
    if not u.GetWindowRect(hwnd, ct.byref(outer)) or not u.GetClientRect(hwnd, ct.byref(client)):
        raise OSError(f"无法读取游戏窗口尺寸（Windows 错误 {ct.get_last_error()}）。")
    # Use the current frame metrics, including the actual non-client area at this DPI.
    border_w = outer.right - outer.left - client.right
    border_h = outer.bottom - outer.top - client.bottom
    if client.right <= 0 or client.bottom <= 0 or min(border_w, border_h) < 0:
        raise OSError("游戏窗口正在切换显示模式，请稍后重试。")
    w, h = width + border_w, height + border_h
    monitor = u.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
    info = _MonitorInfo(cbSize=ct.sizeof(_MonitorInfo))
    if not monitor or not u.GetMonitorInfoW(monitor, ct.byref(info)):
        raise OSError(f"无法读取显示器工作区（Windows 错误 {ct.get_last_error()}）。")
    work = info.rcWork
    if w > work.right - work.left or h > work.bottom - work.top:
        raise ValueError(f"工作区放不下 {width}×{height} 和窗口边框，请在助手选择更小的尺寸。")
    x = min(max(outer.left, work.left), work.right - w)
    y = min(max(outer.top, work.top), work.bottom - h)
    return x, y, w, h


def resize_client(hwnd: int, pid: int, width: int, height: int) -> None:
    """Request a preset in the game's DPI context; the next presents confirm the size."""
    if (any(type(v) is not int or not 0 < v < 2**32 for v in (hwnd, pid, width, height))
            or (width, height) not in WINDOW_SIZES.values()):
        raise ValueError("无效的游戏窗口或尺寸预设。")
    u = _user32()
    _check_owner(u, hwnd, pid)
    target = u.GetWindowDpiAwarenessContext(hwnd)
    previous = target and u.SetThreadDpiAwarenessContext(target)
    if not previous:
        raise OSError("无法匹配游戏窗口的显示缩放设置。")
    try:
        placement = _placement(u, hwnd, width, height)
        _check_owner(u, hwnd, pid)
        flags = _SWP_ASYNCWINDOWPOS | _SWP_NOACTIVATE | _SWP_NOZORDER
        if not u.SetWindowPos(hwnd, None, *placement, flags):
            raise OSError(f"无法调整游戏窗口（Windows 错误 {ct.get_last_error()}）。")
    finally:
        if not u.SetThreadDpiAwarenessContext(previous):
            raise OSError("无法恢复助手的显示缩放设置，请重新启动游戏。")

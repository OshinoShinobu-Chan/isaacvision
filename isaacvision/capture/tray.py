"""Windows 系统托盘图标（仅标准库 + Win32 Shell_NotifyIcon）。

Notes:
    模块只在 Windows 上创建真实托盘图标；非 Windows 平台调用 ``Tray.start``
    会抛出 ``RuntimeError``。不写注册表、不设置开机自启、不打开终端窗口。
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
import time
import uuid
from ctypes import wintypes
from typing import Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_TOOLTIP = "IsaacVision"
MAX_TOOLTIP_CHARS = 127
MIN_TIP_INTERVAL_SECONDS = 1.0
_MAX_TOOLTIP_UTF16_UNITS = 127

_WM_DESTROY = 0x0002
_WM_CLOSE = 0x0010
_WM_COMMAND = 0x0111
_WM_TIMER = 0x0113
_WM_NULL = 0x0000
_WM_CONTEXTMENU = 0x007B
_WM_RBUTTONUP = 0x0205
_WM_APP = 0x8000
_WM_TRAY_CALLBACK = _WM_APP + 1
_WM_TRAY_UPDATE = _WM_APP + 2

_NIF_MESSAGE = 0x00000001
_NIF_ICON = 0x00000002
_NIF_TIP = 0x00000004
_NIM_ADD = 0x00000000
_NIM_MODIFY = 0x00000001
_NIM_DELETE = 0x00000002

_MF_STRING = 0x00000000
_MF_SEPARATOR = 0x00000800
_TPM_RIGHTBUTTON = 0x0002
_TPM_NONOTIFY = 0x0080
_TPM_RETURNCMD = 0x0100
_MB_OK = 0x00000000
_MB_ICONINFORMATION = 0x00000040

_IDI_APPLICATION = 32512
_IDC_ARROW = 32512
_TRAY_ICON_ID = 1
_TIMER_ID = 1

_CMD_SHOW_STATUS = 1
_CMD_TOGGLE_PAUSE = 2
_CMD_OPEN_FOLDER = 3
_CMD_STOP = 4

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
else:  # pragma: no cover - 非 Windows 仅保证可导入
    _user32 = None
    _shell32 = None
    _kernel32 = None

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
ULONG_PTR = ctypes.c_size_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM) if _IS_WINDOWS else ctypes.CFUNCTYPE(
    ctypes.c_ssize_t
)


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", _GUID),
        ("hBalloonIcon", wintypes.HICON),
    ]


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", WPARAM),
        ("lParam", LPARAM),
        ("time", wintypes.DWORD),
        ("pt", _POINT),
    ]


if _IS_WINDOWS:
    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM
    _user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    _user32.UnregisterClassW.restype = wintypes.BOOL
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        ctypes.c_void_p,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    _user32.DefWindowProcW.restype = LRESULT
    _user32.GetMessageW.argtypes = [ctypes.POINTER(_MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = ctypes.c_int
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
    _user32.DispatchMessageW.restype = LRESULT
    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL
    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.PostQuitMessage.restype = None
    _user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    _user32.LoadIconW.restype = wintypes.HICON
    _user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    _user32.LoadCursorW.restype = wintypes.HANDLE
    _user32.CreatePopupMenu.argtypes = []
    _user32.CreatePopupMenu.restype = wintypes.HMENU
    _user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ULONG_PTR, wintypes.LPCWSTR]
    _user32.AppendMenuW.restype = wintypes.BOOL
    _user32.TrackPopupMenuEx.argtypes = [
        wintypes.HMENU,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        ctypes.c_void_p,
    ]
    _user32.TrackPopupMenuEx.restype = ctypes.c_int
    _user32.DestroyMenu.argtypes = [wintypes.HMENU]
    _user32.DestroyMenu.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
    _user32.MessageBoxW.restype = ctypes.c_int
    _user32.SetTimer.argtypes = [wintypes.HWND, ULONG_PTR, wintypes.UINT, ctypes.c_void_p]
    _user32.SetTimer.restype = ULONG_PTR
    _user32.KillTimer.argtypes = [wintypes.HWND, ULONG_PTR]
    _user32.KillTimer.restype = wintypes.BOOL

    _shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
    _shell32.Shell_NotifyIconW.restype = wintypes.BOOL

    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE


def _utf16_units(text: str) -> int:
    """Return the number of UTF-16 code units in *text*."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _truncate_utf16(text: str, limit: int) -> str:
    """Truncate *text* to at most *limit* UTF-16 code units with an ellipsis."""
    if _utf16_units(text) <= limit:
        return text
    budget = max(0, limit - 1)
    out: list[str] = []
    used = 0
    for char in text:
        units = 2 if ord(char) > 0xFFFF else 1
        if used + units > budget:
            break
        out.append(char)
        used += units
    return "".join(out) + "…"


def format_tooltip(text: str) -> str:
    """Format status *text* for the Win32 tray tooltip.

    Args:
        text: Status text; may contain Chinese and other Unicode characters.

    Returns:
        A single-line tooltip of at most 127 UTF-16 code units. Empty or
        whitespace-only input falls back to :data:`DEFAULT_TOOLTIP`.

    Raises:
        TypeError: If *text* is not a ``str``.

    Notes:
        Line breaks, tabs and NUL characters are replaced by spaces because
        the Win32 ``szTip`` field is a single-line buffer.
    """
    if not isinstance(text, str):
        raise TypeError("tooltip 文本必须是 str")
    cleaned = (
        text.replace("\x00", " ")
        .replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
        .strip()
    )
    if not cleaned:
        cleaned = DEFAULT_TOOLTIP
    return _truncate_utf16(cleaned, _MAX_TOOLTIP_UTF16_UNITS)


def format_pause_menu_label(paused: bool) -> str:
    """Return the Chinese pause/resume menu label for *paused*."""
    return "继续采集" if paused else "暂停采集"


def format_status_dialog(status_text: str, paused: bool) -> str:
    """Build the Chinese status dialog body shown on demand.

    Args:
        status_text: Latest raw status text supplied through ``Tray.update``.
        paused: Whether the manual pause toggle is active.

    Notes:
        When *status_text* uses the ``"IsaacVision · ..."`` worker format, the
        dialog reports that text directly instead of adding an active-recording
        label, so pending-confirmation states are never shown as recording.
    """
    detail = format_tooltip(status_text)
    if not paused and detail.startswith("IsaacVision · "):
        return "当前状态：" + detail.removeprefix("IsaacVision · ")
    state_text = "已暂停" if paused else "采集中"
    if detail and detail != DEFAULT_TOOLTIP:
        return f"当前状态：{state_text}\n\n{detail}"
    return f"当前状态：{state_text}"


def _win32_error(action: str) -> OSError:
    """Build an ``OSError`` describing the current Win32 last error."""
    code = ctypes.get_last_error()
    if code:
        try:
            detail = ctypes.FormatError(code).strip()
        except Exception:  # pragma: no cover - 极旧系统
            detail = ""
        if detail:
            return OSError(code, f"{action} 失败：{detail}（Win32 错误 {code}）")
        return OSError(code, f"{action} 失败（Win32 错误 {code}）")
    return OSError(f"{action} 失败")


class Tray:
    """Windows 系统托盘图标控制器（后台线程 + Win32 Shell_NotifyIcon）。

    使用系统默认应用程序图标创建一个隐藏消息窗口与托盘图标，在独立后台线程
    中运行消息循环。菜单提供“查看当前状态”“暂停采集/继续采集”“打开数据目录”和
    “停止本次采集”项。托盘不会自动弹窗，不会显示终端窗口，也不会在启动时
    抢占焦点。

    Notes:
        - 必须在主线程之外由调用方负责生命周期：先 :meth:`start`，运行中可
          调用 :meth:`update`，退出时调用 :meth:`close`；``close`` 可重复调用。
        - ``start`` 会阻塞等待图标创建结果；创建失败或超时抛出
          ``RuntimeError``，调用方不应在无托盘的情况下继续采集。
        - 回调在托盘线程中直接执行并捕获 ``Exception``，异常只记录日志，不会
          传播到主程序；回调应尽快返回，避免阻塞托盘消息循环。
        - ``update`` 线程安全，实际 tooltip 修改频率不超过 1 Hz，并在托盘线程
          中通过 ``Shell_NotifyIconW(NIM_MODIFY)`` 应用。
        - 托盘不处理叠加层授权；暂停/继续只切换手动暂停状态并触发
          ``on_pause``。
        - 关闭后再次 ``start`` 会抛出 ``RuntimeError``；启动失败后允许重试。
        - 不写注册表，不注册开机自启，不创建快捷方式，仅使用系统共享图标。

    Attributes:
        open_folder (Callable[[], None]): “打开数据目录”菜单项触发的回调。
        on_pause (Callable[[bool], None]): 暂停/继续菜单项触发的回调，参数为
            切换后的暂停状态（``True`` 表示已暂停）。
        on_stop (Callable[[], None]): “停止本次采集”菜单项触发的回调。
    """

    _JOIN_TIMEOUT_SECONDS = 5.0

    def __init__(
        self,
        open_folder: Callable[[], None],
        on_pause: Callable[[bool], None],
        on_stop: Callable[[], None],
    ) -> None:
        self.open_folder = open_folder
        self.on_pause = on_pause
        self.on_stop = on_stop

        self._lock = threading.RLock()
        self._state = "new"  # new | starting | running | closing | closed
        self._paused = False
        self._status_text = DEFAULT_TOOLTIP
        self._close_requested = False
        self._error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._ready: Optional[threading.Event] = None
        self._hwnd: Optional[int] = None
        self._icon_added = False
        self._last_tip_time: Optional[float] = None
        self._last_tip_text: Optional[str] = None
        self._wndproc_ref: Optional[WNDPROC] = None

    @property
    def paused(self) -> bool:
        """Whether capture is currently marked paused (thread-safe)."""
        with self._lock:
            return self._paused

    @property
    def status_text(self) -> str:
        """Latest raw status text supplied through :meth:`update`."""
        with self._lock:
            return self._status_text

    @property
    def is_running(self) -> bool:
        """Whether the tray thread is running and the icon is registered."""
        with self._lock:
            return self._state == "running" and self._icon_added

    def start(self) -> None:
        """Start the tray thread and wait until the icon has been created.

        Raises:
            RuntimeError: If the tray was already closed, creation timed out,
                or Win32 failed to register the window class, create the hidden
                window, or add the notification icon.

        Notes:
            Calling ``start`` while already running is a no-op. The method is
            not intended to be called from the tray thread itself.
        """
        if not _IS_WINDOWS:
            raise RuntimeError("系统托盘仅支持 Windows")

        with self._lock:
            if self._close_requested or self._state in ("closing", "closed"):
                raise RuntimeError("托盘已关闭，不能重新启动")
            if self._state == "running" and self._thread is not None and self._thread.is_alive():
                return
            if self._state == "starting" and self._ready is not None:
                ready = self._ready
                thread = None
            else:
                ready = threading.Event()
                self._ready = ready
                self._error = None
                self._state = "starting"
                self._ready_event = ready
                self._thread = threading.Thread(
                    target=self._thread_main,
                    args=(ready,),
                    name="IsaacVisionTray",
                    daemon=True,
                )
                thread = self._thread

        if thread is not None:
            thread.start()

        if not ready.wait(self._JOIN_TIMEOUT_SECONDS):
            self.close()
            raise RuntimeError("托盘图标启动超时")

        with self._lock:
            state = self._state
            error = self._error
        if error is not None:
            raise RuntimeError(f"创建托盘图标失败：{error}")
        if state != "running":
            raise RuntimeError("创建托盘图标失败：托盘未进入运行状态")

    def update(self, text: str) -> None:
        """Update the tray tooltip text in a thread-safe, rate-limited way.

        Args:
            text: New status text; may contain Chinese characters. Line breaks
                are flattened and text longer than the Win32 tooltip limit is
                truncated with an ellipsis.

        Raises:
            TypeError: If *text* is not a ``str``.

        Notes:
            The latest text is stored immediately. The actual tooltip
            modification is coalesced on the tray thread to at most once per
            second; updates sent before ``start`` or after ``close`` are kept
            as state only.
        """
        if not isinstance(text, str):
            raise TypeError("tooltip 文本必须是 str")
        with self._lock:
            self._status_text = text
            hwnd = self._hwnd
            active = self._state == "running" and self._icon_added
        if active and hwnd:
            if not _user32.PostMessageW(hwnd, _WM_TRAY_UPDATE, 0, 0):
                logger.debug("PostMessageW(update) 失败: %s", _win32_error("投递更新消息"))

    def close(self) -> None:
        """Stop the tray thread and remove the icon; safe to call repeatedly.

        Notes:
            Posts ``WM_CLOSE`` to the hidden window and joins the tray thread
            for up to a few seconds. Calling from the tray thread itself (for
            example inside a callback) only schedules the close without
            joining the current thread.
        """
        with self._lock:
            self._close_requested = True
            if self._state in ("new", "closed"):
                self._state = "closed"
            elif self._state != "starting" or self._hwnd is not None:
                if self._state == "running":
                    self._state = "closing"
            hwnd = self._hwnd
            thread = self._thread

        if _IS_WINDOWS and hwnd:
            _user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)

        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(self._JOIN_TIMEOUT_SECONDS)

        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._state = "closed"

    def _thread_main(self, ready: threading.Event) -> None:
        error: Optional[str] = None
        try:
            self._run_message_loop()
        except Exception as exc:  # noqa: BLE001 - 启动失败必须回报给 start()
            logger.exception("托盘线程异常退出")
            error = str(exc) or type(exc).__name__
        finally:
            with self._lock:
                if error is not None:
                    self._error = error
                self._hwnd = None
                self._icon_added = False
                self._state = "closed"
            ready.set()

    def _run_message_loop(self) -> None:
        hinst = _kernel32.GetModuleHandleW(None)
        if not hinst:
            raise _win32_error("GetModuleHandleW")
        class_name = f"IsaacVisionTrayWindow_{uuid.uuid4().hex}"
        wndproc = WNDPROC(self._wnd_proc)
        self._wndproc_ref = wndproc
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.style = 0
        wc.lpfnWndProc = wndproc
        wc.cbClsExtra = 0
        wc.cbWndExtra = 0
        wc.hInstance = hinst
        wc.hIcon = _user32.LoadIconW(None, _IDI_APPLICATION)
        wc.hIconSm = None
        wc.hCursor = _user32.LoadCursorW(None, _IDC_ARROW)
        wc.hbrBackground = None
        wc.lpszMenuName = None
        wc.lpszClassName = class_name
        atom = _user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            raise _win32_error("RegisterClassExW")
        hwnd = None
        try:
            hwnd = _user32.CreateWindowExW(
                0,
                class_name,
                "IsaacVisionTray",
                0,
                0,
                0,
                0,
                0,
                None,
                None,
                hinst,
                None,
            )
            if not hwnd:
                raise _win32_error("CreateWindowExW")

            with self._lock:
                initial_tip = format_tooltip(self._status_text)
            data = self._make_icon_data(hwnd, _NIF_MESSAGE | _NIF_ICON | _NIF_TIP, wc.hIcon, initial_tip)
            if not _shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(data)):
                raise _win32_error("Shell_NotifyIconW(NIM_ADD)")

            with self._lock:
                self._hwnd = int(hwnd)
                self._icon_added = True
                self._last_tip_time = None
                self._last_tip_text = initial_tip
                if self._close_requested:
                    state = "closing"
                else:
                    state = "running"
                self._state = state

            if state == "closing":
                self._ready_signal()
                return

            self._ready_signal()
            self._pump_messages()
        finally:
            self._remove_icon()
            if hwnd:
                _user32.KillTimer(hwnd, _TIMER_ID)
                _user32.DestroyWindow(hwnd)
            _user32.UnregisterClassW(class_name, hinst)
            self._wndproc_ref = None

    def _ready_signal(self) -> None:
        with self._lock:
            ready = self._ready
        if ready is not None:
            ready.set()

    def _pump_messages(self) -> None:
        msg = _MSG()
        while True:
            result = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if result == 0:
                break
            if result == -1:
                raise _win32_error("GetMessageW")
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))

    def _make_icon_data(
        self,
        hwnd: int,
        flags: int,
        icon: Optional[int],
        tip: str,
    ) -> _NOTIFYICONDATAW:
        data = _NOTIFYICONDATAW()
        data.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        data.hWnd = hwnd
        data.uID = _TRAY_ICON_ID
        data.uFlags = flags
        data.uCallbackMessage = _WM_TRAY_CALLBACK
        data.hIcon = icon
        data.szTip = tip
        return data

    def _remove_icon(self) -> None:
        if not _IS_WINDOWS:
            return
        with self._lock:
            hwnd = self._hwnd
            added = self._icon_added
            self._icon_added = False
        if hwnd and added:
            data = self._make_icon_data(hwnd, 0, None, "")
            if not _shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(data)):
                logger.debug("Shell_NotifyIconW(NIM_DELETE) 返回失败（图标可能已移除）")

    def _wnd_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        try:
            if msg == _WM_TRAY_CALLBACK:
                event = int(lparam) & 0xFFFF
                if event in (_WM_RBUTTONUP, _WM_CONTEXTMENU):
                    self._show_menu()
                return 0
            if msg == _WM_COMMAND:
                self._handle_command(int(wparam) & 0xFFFF)
                return 0
            if msg == _WM_TRAY_UPDATE:
                self._flush_tooltip()
                return 0
            if msg == _WM_TIMER:
                if wparam == _TIMER_ID:
                    _user32.KillTimer(hwnd, _TIMER_ID)
                    self._flush_tooltip()
                    return 0
            if msg == _WM_CLOSE:
                _user32.DestroyWindow(hwnd)
                return 0
            if msg == _WM_DESTROY:
                self._remove_icon()
                _user32.PostQuitMessage(0)
                return 0
        except Exception:  # noqa: BLE001 - 窗口过程绝不能向 Win32 抛异常
            logger.exception("托盘窗口过程处理消息失败: msg=0x%X", msg)
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _flush_tooltip(self) -> None:
        if not _IS_WINDOWS:
            return
        with self._lock:
            hwnd = self._hwnd
            if not hwnd or not self._icon_added or self._state not in ("running", "closing"):
                return
            text = format_tooltip(self._status_text)
            now = time.monotonic()
            last_time = self._last_tip_time
            last_text = self._last_tip_text

        if last_time is not None and text == last_text:
            return

        if last_time is not None:
            elapsed = now - last_time
            if elapsed < MIN_TIP_INTERVAL_SECONDS:
                delay_ms = max(1, int(math.ceil((MIN_TIP_INTERVAL_SECONDS - elapsed) * 1000)))
                if not _user32.SetTimer(hwnd, _TIMER_ID, delay_ms, None):
                    logger.debug("SetTimer 失败: %s", _win32_error("SetTimer"))
                return

        data = self._make_icon_data(hwnd, _NIF_TIP, None, text)
        if not _shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(data)):
            logger.debug("Shell_NotifyIconW(NIM_MODIFY) 失败: %s", _win32_error("Shell_NotifyIconW(NIM_MODIFY)"))
            # Without a visible control the user cannot pause or stop.
            self.close()
            return

        with self._lock:
            self._last_tip_time = time.monotonic()
            self._last_tip_text = text

    def _show_menu(self) -> None:
        if not _IS_WINDOWS:
            return
        with self._lock:
            paused = self._paused
            hwnd = self._hwnd
        menu = _user32.CreatePopupMenu()
        if not menu:
            logger.debug("CreatePopupMenu 失败: %s", _win32_error("CreatePopupMenu"))
            return
        try:
            _user32.AppendMenuW(menu, _MF_STRING, _CMD_SHOW_STATUS, "查看当前状态")
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, _MF_STRING, _CMD_TOGGLE_PAUSE, format_pause_menu_label(paused))
            _user32.AppendMenuW(menu, _MF_STRING, _CMD_OPEN_FOLDER, "打开数据目录")
            _user32.AppendMenuW(menu, _MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(menu, _MF_STRING, _CMD_STOP, "停止本次采集")

            point = _POINT()
            if not _user32.GetCursorPos(ctypes.byref(point)):
                point.x = 0
                point.y = 0
            _user32.SetForegroundWindow(hwnd)
            command = _user32.TrackPopupMenuEx(
                menu,
                _TPM_RIGHTBUTTON | _TPM_RETURNCMD | _TPM_NONOTIFY,
                point.x,
                point.y,
                hwnd,
                None,
            )
            _user32.PostMessageW(hwnd, _WM_NULL, 0, 0)
        finally:
            _user32.DestroyMenu(menu)

        if command:
            self._handle_command(int(command))

    def _handle_command(self, command: int) -> None:
        if command == _CMD_SHOW_STATUS:
            self._show_status_dialog()
        elif command == _CMD_TOGGLE_PAUSE:
            self._toggle_pause()
        elif command == _CMD_OPEN_FOLDER:
            self._invoke_callback(self.open_folder)
        elif command == _CMD_STOP:
            self._invoke_callback(self.on_stop)

    def _toggle_pause(self) -> None:
        with self._lock:
            self._paused = not self._paused
            paused = self._paused
        self._invoke_callback(self.on_pause, paused)

    def _show_status_dialog(self) -> None:
        if not _IS_WINDOWS:
            return
        with self._lock:
            paused = self._paused
            text = self._status_text
            hwnd = self._hwnd
        _user32.MessageBoxW(
            hwnd,
            format_status_dialog(text, paused),
            "IsaacVision 当前状态",
            _MB_OK | _MB_ICONINFORMATION,
        )

    def _invoke_callback(self, callback: Callable[..., None], *args: object) -> None:
        try:
            callback(*args)
        except Exception:  # noqa: BLE001 - 回调异常不能影响托盘或主程序
            logger.exception("托盘回调执行失败")

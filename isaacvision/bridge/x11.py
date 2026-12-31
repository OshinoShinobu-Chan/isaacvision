"""X11 foreground-window access for the Linux game client."""

from __future__ import annotations

import select
import socket
import threading
from functools import wraps

import numpy as np
from Xlib import XK
from Xlib.error import ConnectionClosedError

from ..config import Timeouts, validate_size
from .actions import validate_mask

_KEYSYMS = tuple(
    XK.string_to_keysym(name)
    for name in (
        "w",
        "a",
        "s",
        "d",
        "Up",
        "Left",
        "Down",
        "Right",
        "Control_L",
        "space",
        "q",
        "e",
        "Escape",
    )
)


def _xlib():
    try:
        from Xlib import X, display, error
        from Xlib.ext import xtest
    except ImportError as exc:
        raise OSError("python-xlib is required for X11 window access") from exc
    return X, display, xtest, error


def _require_local_display(name: str) -> None:
    """Reject remote X display names before making a connection."""
    if not isinstance(name, str) or not name:
        raise ValueError("display must be a local X display name")
    value = name.removeprefix("unix/")
    if not value.startswith(":") or "/" in value or "@" in value:
        raise ValueError("only an independent local X display is allowed")


def _descendants(window, xerror):
    yield window
    try:
        for child in window.query_tree().children:
            yield from _descendants(child, xerror)
    except (OSError, xerror):
        return


def _title(window, xerror):
    try:
        value = window.get_wm_name()
        if isinstance(value, bytes):
            return value.decode(errors="replace")
        return value or ""
    except (OSError, xerror):
        return ""


def _bounded(method):
    """Bound the outermost X operation, including any nested focus checks."""

    @wraps(method)
    def bound(self, *args, **kwargs):
        if not self._deadline or self._busy:
            return method(self, *args, **kwargs)
        self._busy = True
        self._deadline(self.timeouts.x11)
        try:
            return method(self, *args, **kwargs)
        finally:
            self._deadline(self.timeouts.idle)
            self._busy = False

    return bound


class GameWindow:
    """Manage input and RGB capture for one explicitly selected X11 game window.

    Notes:
        The X connection is private to this object and is never used to capture
        the desktop. Any failed check invalidates the object and releases keys.
        ``xid`` must identify the visible game client with the requested size.

    Attributes:
        display (str): Independent local X display name used for this connection.
        xid (int): X window ID supplied by the caller.
        width (int): Required client-area width in pixels.
        height (int): Required client-area height in pixels.
        timeouts (Timeouts): X operation, idle and guard deadlines for this instance.
        interrupted (threading.Event): Set after the idle keyboard guard has
            invalidated the window and attempted to release all held keys.
    """

    def __init__(
        self,
        display: str,
        xid: int,
        *,
        size: tuple[int, int],
        timeouts: Timeouts,
        deadline=None,
    ):
        _require_local_display(display)
        self.width, self.height = validate_size(*size)
        self.timeouts = timeouts
        self._deadline, self._busy = deadline, False
        X, display_module, xtest, error = _xlib()
        try:
            self._display = display_module.Display(display)
            self._window = self._display.create_resource_object("window", xid)
            self._xtest = xtest
            self._X = X
            self._xerror = error.XError
            self._errors = (OSError, error.XError, ConnectionClosedError)
            self._keycodes = tuple(self._display.keysym_to_keycode(k) for k in _KEYSYMS)
            if 0 in self._keycodes or len(set(self._keycodes)) != len(self._keycodes):
                raise OSError("X11 keymap must have distinct keycodes for all action keys")
            self._held: set[int] = set()
            self._closed = False
            self._connection_closed = False
            self._guard = None
            self._lock = threading.RLock()
            self.interrupted = threading.Event()
            self._done = threading.Event()
            self._failure = None
            self.display = display
            self.xid = xid
            self.check()
        except (OSError, error.XError, ConnectionClosedError):
            connection = getattr(self, "_display", None)
            if connection is not None:
                connection.close()
            raise

    @_bounded
    def watch(self, conn: socket.socket):
        """Release keyboard input on focus loss or disconnect, including between steps."""
        if self._guard or self._closed:
            raise RuntimeError("keyboard guard cannot be restarted")
        X, display, _, _ = _xlib()
        monitor = display.Display(self.display)
        try:
            focus = self._display.get_input_focus().focus
            self.check()
            target = monitor.create_resource_object("window", focus.id)
            target.change_attributes(event_mask=X.FocusChangeMask | X.StructureNotifyMask)
            monitor.sync()
            self.check()
        except BaseException:
            monitor.close()
            raise

        def guard():
            poll = select.poll()
            poll.register(conn, select.POLLRDHUP | select.POLLHUP | select.POLLERR)
            poll.register(monitor, select.POLLIN)
            try:
                while not self._done.is_set():
                    for fd, _ in poll.poll(max(1, round(self.timeouts.guard_poll * 1000))):
                        if fd == conn.fileno():
                            raise ConnectionError("game socket disconnected")
                    while monitor.pending_events():
                        if monitor.next_event().type in (
                            X.FocusOut,
                            X.UnmapNotify,
                            X.DestroyNotify,
                        ):
                            raise OSError("foreground game lost")
            except self._errors as exc:
                with self._lock:
                    self._closed = True
                    self._failure = str(exc)
                    try:
                        self._release_keys(monitor)
                    except OSError as failure:
                        self._failure += f"; {failure}"
                    finally:
                        self.interrupted.set()
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            finally:
                try:
                    monitor.close()
                except self._errors:
                    pass

        self._guard = threading.Thread(target=guard, daemon=True, name="iv-keyboard")
        self._guard.start()

    def _release_keys(self, connection=None):
        with self._lock:
            self._release_on(connection or self._display)

    def _release_on(self, connection):
        if not getattr(self, "_held", None):
            return
        failures = []
        for keycode in tuple(self._held):
            try:
                self._xtest.fake_input(connection, self._X.KeyRelease, keycode)
            except self._errors as exc:
                failures.append(exc)
        self._held.clear()
        try:
            connection.sync()
        except self._errors as exc:
            failures.append(exc)
        if failures:
            raise OSError(f"failed to release one or more X11 keys: {failures[0]}") from failures[0]

    def _fail(self, message: str):
        self._closed = True
        try:
            self._release_keys()
        except OSError as exc:
            raise OSError(f"{message}; additionally, {exc}") from exc
        raise OSError(message)

    def _focused(self) -> bool:
        focus = self._display.get_input_focus().focus
        if isinstance(focus, int):
            return focus == self.xid
        if focus.id != self.xid:
            outer = self._window.query_tree().parent
            if (
                focus.id == outer.id
                and "binding of isaac" in _title(outer, self._xerror).casefold()
            ):
                return True
        current = focus
        for _ in range(64):
            try:
                if current.id == self.xid:
                    return True
                parent = current.query_tree().parent
                if parent.id == current.id or parent.id == self._display.screen().root.id:
                    return False
                current = parent
            except self._errors:
                return False
        return False

    @_bounded
    def check(self) -> None:
        """Verify that the bound client exists, is visible, focused, and sized correctly."""
        if self._closed:
            raise OSError(self._failure or "game window is closed or invalid")
        try:
            attributes = self._window.get_attributes()
            geometry = self._window.get_geometry()
            self._display.sync()
            if attributes.map_state != self._X.IsViewable:
                self._fail("game window is not visible")
            if (geometry.width, geometry.height) != (self.width, self.height):
                self._fail(
                    f"game window {geometry.width}x{geometry.height} does not match "
                    f"requested size {self.width}x{self.height}"
                )
            if not self._focused():
                self._fail("game window does not have focus")
        except self._errors as exc:
            if self._closed:
                raise OSError(self._failure or str(exc)) from exc
            self._fail(f"game window check failed: {exc}")

    @_bounded
    def read_rgb(self) -> np.ndarray:
        """Capture the bound client area and return a copied uint8 RGB image."""
        self.check()
        try:
            image = self._window.get_image(
                0, 0, self.width, self.height, self._X.ZPixmap, 0xFFFFFFFF
            )
            self._display.sync()
            self.check()
            screen = self._display.screen()
            depth = self._window.get_geometry().depth
            visual_info = next(v for v in screen.allowed_depths if v.depth == depth).visuals
            visual = next(
                v for v in visual_info if v.visual_id == self._window.get_attributes().visual
            )
            data = image.data
            setup = self._display.display.info
            pixmap_format = next(v for v in setup.pixmap_formats if v.depth == depth)
            bits_per_pixel = pixmap_format.bits_per_pixel
            scanline_pad = pixmap_format.scanline_pad
            stride = ((self.width * bits_per_pixel + scanline_pad - 1) // scanline_pad) * (
                scanline_pad // 8
            )
            if (
                depth != 24
                or visual.visual_class != self._X.TrueColor
                or (visual.red_mask, visual.green_mask, visual.blue_mask)
                != (0xFF0000, 0x00FF00, 0x0000FF)
                or bits_per_pixel != 32
                or scanline_pad != 32
                or setup.image_byte_order != self._X.LSBFirst
                or stride != self.width * 4
                or len(data) != stride * self.height
            ):
                self._fail("unsupported X11 image layout; expected 24-bit little-endian BGRX")
            bgra = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 4)
            return bgra[:, :, 2::-1].copy()
        except (*self._errors, AttributeError, StopIteration, ValueError, TypeError) as exc:
            self._fail(f"X11 image read failed: {exc}")

    @_bounded
    def apply(self, mask: int) -> None:
        """Apply a valid keyboard mask, releasing old keys before pressing new ones."""
        if self._closed:
            raise OSError("game window is closed or invalid")
        mask = validate_mask(mask)
        wanted = {code for bit, code in enumerate(self._keycodes) if mask & (1 << bit)}
        try:
            with self._lock:
                # On this private server the focus check and key diff must
                # complete without another client switching the foreground.
                self._display.grab_server()
                try:
                    self.check()
                    for keycode in sorted(self._held - wanted):
                        self._xtest.fake_input(self._display, self._X.KeyRelease, keycode)
                        self._held.remove(keycode)
                    for keycode in sorted(wanted - self._held):
                        self._xtest.fake_input(self._display, self._X.KeyPress, keycode)
                        self._held.add(keycode)
                finally:
                    self._display.ungrab_server()
                    self._display.sync()
        except self._errors as exc:
            self._fail(f"XTEST key dispatch failed: {exc}")

    @_bounded
    def release(self) -> None:
        """Release keys currently held by this object."""
        if not self._closed:
            try:
                self._release_keys()
            except OSError:
                self._closed = True
                raise

    @_bounded
    def close(self) -> None:
        """Release keys and close the private X connection; safe to repeat."""
        if self._connection_closed:
            return
        self._done.set()
        if self._guard:
            self._guard.join(timeout=self.timeouts.stop)
        failure = None
        try:
            self._release_keys()
        except OSError as exc:
            failure = exc
        self._closed = True
        try:
            self._display.close()
        except self._errors as exc:
            if failure is None:
                failure = OSError(f"failed to close X11 connection: {exc}")
                failure.__cause__ = exc
        finally:
            self._connection_closed = True
        if failure is not None:
            raise failure


def find_game(display: str, *, size: tuple[int, int]) -> int | None:
    """Find a unique visible window of the requested size whose title names the game."""
    _require_local_display(display)
    width, height = validate_size(*size)
    X, display_module, _, error = _xlib()
    connection = display_module.Display(display)
    try:
        matches = []
        for window in _descendants(connection.screen().root, error.XError):
            try:
                if window.id == connection.screen().root.id:
                    continue
                if "binding of isaac" not in _title(window, error.XError).casefold():
                    continue
                if window.get_attributes().map_state != X.IsViewable:
                    continue
                geometry = window.get_geometry()
                if (geometry.width, geometry.height) == (width, height):
                    matches.append(window.id)
                else:
                    # Wine's titled top-level includes the non-client frame;
                    # OpenGL presents to its unnamed X11 child.
                    for child in window.query_tree().children:
                        client = child.get_geometry()
                        if (client.width, client.height) == (
                            width,
                            height,
                        ) and child.get_attributes().map_state == X.IsViewable:
                            matches.append(child.id)
            except (OSError, error.XError):
                continue
        if len(matches) > 1:
            raise OSError("multiple visible Binding of Isaac windows match")
        return matches[0] if matches else None
    finally:
        connection.close()

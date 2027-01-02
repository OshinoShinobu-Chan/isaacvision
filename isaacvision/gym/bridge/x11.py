"""X11 foreground-window access for the Linux game client."""

from __future__ import annotations

import select
import socket
import threading
from collections.abc import Callable, Iterator
from functools import wraps
from time import monotonic
from typing import TYPE_CHECKING, Concatenate, NoReturn, ParamSpec, TypeVar

import numpy as np
from numpy.typing import NDArray
from Xlib import XK
from Xlib.error import CatchError, ConnectionClosedError
from Xlib.ext import damage

from ..config import Timeouts

if TYPE_CHECKING:
    from Xlib.display import Display
    from Xlib.xobject.drawable import Window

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
_MAX_DRAWS = 4096
_P = ParamSpec("_P")
_T = TypeVar("_T")


def _xlib():
    try:
        from Xlib import X, display, error
        from Xlib.ext import xtest
    except ImportError as exc:
        raise OSError("python-xlib is required for X11 window access") from exc
    return X, display, xtest, error


def _require_local_display(name: str) -> None:
    """Reject remote X display names before making a connection."""
    value = name.removeprefix("unix/")
    if not value.startswith(":") or "/" in value or "@" in value:
        raise ValueError("only an independent local X display is allowed")


def _descendants(window: Window, xerror: type[Exception]) -> Iterator[Window]:
    yield window
    try:
        for child in window.query_tree().children:
            yield from _descendants(child, xerror)
    except (OSError, xerror):
        return


def _title(window: Window, xerror: type[Exception]) -> str:
    try:
        value = window.get_wm_name()
        if isinstance(value, bytes):
            return value.decode(errors="replace")
        return value or ""
    except (OSError, xerror):
        return ""


def _bounded(
    method: Callable[Concatenate[GameWindow, _P], _T],
) -> Callable[Concatenate[GameWindow, _P], _T]:
    """Bound the outermost X operation, including any nested focus checks."""

    @wraps(method)
    def bound(self: GameWindow, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        if self._deadline is None or self._busy:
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
        Callers supply validated display dimensions, masks and present counters.
        Verified capture requires a private Xvfb and a pre-swap barrier. The
        caller must keep the game blocked before each new segment's first swap
        until ``arm_draw`` returns, and block the next draw during capture.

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
        deadline: Callable[[float], None] | None = None,
    ) -> None:
        _require_local_display(display)
        self.width, self.height = size
        self.timeouts = timeouts
        self._deadline, self._busy = deadline, False
        X, display_module, xtest, error = _xlib()
        self._display = display_module.Display(display)
        try:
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
            self._guard: threading.Thread | None = None
            self._lock = threading.RLock()
            self.interrupted = threading.Event()
            self._done = threading.Event()
            self._failure: str | None = None
            self._damage: int | None = None
            self._first_present: int | None = None
            self._last_present = 0
            self.display = display
            self.xid = xid
            self.check()
        except (OSError, error.XError, ConnectionClosedError):
            self._display.close()
            raise

    @_bounded
    def watch(self, conn: socket.socket) -> None:
        """Release keys on focus loss, window removal, or disconnect, including while idle."""
        if self._guard or self._closed:
            raise RuntimeError("keyboard guard cannot be restarted")
        X, display, _, _ = _xlib()
        monitor = display.Display(self.display)
        try:
            focus = self._display.get_input_focus().focus
            self.check()
            on_error = CatchError()
            target = monitor.create_resource_object("window", focus.id)
            target.change_attributes(
                event_mask=X.FocusChangeMask | X.StructureNotifyMask, onerror=on_error
            )
            if focus.id != self.xid:
                client = monitor.create_resource_object("window", self.xid)
                client.change_attributes(event_mask=X.StructureNotifyMask, onerror=on_error)
            monitor.sync()
            if (failure := on_error.get_error()) is not None:
                raise OSError(f"X11 keyboard guard setup failed: {failure}") from failure
            self.check()
        except BaseException:
            monitor.close()
            raise

        def guard() -> None:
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

    def _release_keys(self, connection: Display | None = None) -> None:
        with self._lock:
            self._release_on(connection or self._display)

    def _release_on(self, connection: Display) -> None:
        if not self._held:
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

    def _fail(self, message: str) -> NoReturn:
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

    def _draw_events(self, *, discard: bool = False) -> int:
        """Drain X events from the capture connection, never from the guard."""
        pending = self._display.pending_events()
        if pending > _MAX_DRAWS:
            self._fail("too many pending X11 draw events")
        count = 0
        for _ in range(pending):
            event = self._display.next_event()
            if event.type in (self._X.FocusOut, self._X.UnmapNotify, self._X.DestroyNotify):
                self._fail("foreground game lost during X11 draw verification")
            if event.type != self._display.extension_event.DamageNotify:
                continue
            if event.send_event or event.damage != self._damage or event.drawable.id != self.xid:
                self._fail("foreign or synthetic X11 draw event")
            if discard:
                continue
            area, geometry = event.area, event.drawable_geometry
            if (area.x, area.y, area.width, area.height) != (0, 0, self.width, self.height) or (
                geometry.width,
                geometry.height,
            ) != (self.width, self.height):
                self._fail("partial or resized X11 draw")
            if event.level != damage.DamageReportRawRectangles:
                self._fail("unexpected X11 damage report level")
            count += 1
        return count

    @_bounded
    def arm_draw(self, present: int) -> None:
        """Bind the next verified capture to the first swap after a DRAW barrier."""
        self.check()
        if present <= self._last_present:
            self._fail("invalid first X11 draw sequence")
        if self._first_present is not None:
            self._fail("previous first X11 draw was not captured")
        try:
            if self._damage is None:
                if not self._display.has_extension(damage.extname):
                    self._fail("DAMAGE is required for X11 draw verification")
                version = self._display.damage_query_version()
                if (version.major_version, version.minor_version) < (1, 0):
                    self._fail("X11 draw verification requires DAMAGE 1.0 or later")
                # python-xlib's shortcut does not expose an asynchronous error
                # handler. Close releases this resource ID with the connection.
                connection = self._display.display
                self._damage = connection.allocate_resource_id()
                on_error = CatchError()
                focus = self._display.get_input_focus().focus
                if isinstance(focus, int):
                    self._fail("game focus cannot be monitored for X11 draw verification")
                focus.change_attributes(
                    event_mask=self._X.FocusChangeMask | self._X.StructureNotifyMask,
                    onerror=on_error,
                )
                if focus.id != self.xid:
                    self._window.change_attributes(
                        event_mask=self._X.StructureNotifyMask, onerror=on_error
                    )
                damage.DamageCreate(
                    display=connection,
                    opcode=connection.get_extension_major(damage.extname),
                    damage=self._damage,
                    drawable=self.xid,
                    level=damage.DamageReportRawRectangles,
                    onerror=on_error,
                )
                self._display.sync()
                if (error := on_error.get_error()) is not None:
                    raise error
            # The subscription reports existing pixels; later barriers also
            # follow unlabelled loading draws. The game is blocked pre-swap.
            self.check()
            self._draw_events(discard=True)
            self._first_present = present
        except self._errors as exc:
            if self._closed:
                raise
            self._fail(f"X11 draw setup failed: {exc}")

    def _wait_draw(self, present: int) -> None:
        if self._damage is None:
            self._fail("missing X11 draw barrier")
        if self._first_present is not None:
            if present != self._first_present:
                self._fail("X11 draw sequence does not match the first swap barrier")
            expected = 1
        else:
            expected = present - self._last_present
        if not 1 <= expected <= _MAX_DRAWS:
            self._fail("stale or excessive X11 draw interval")

        deadline = monotonic() + self.timeouts.x11
        count = self._draw_events()
        while count < expected:
            remaining = deadline - monotonic()
            if remaining <= 0 or not select.select([self._display], [], [], remaining)[0]:
                self._fail(f"missing X11 draw: {count} of {expected}")
            count += self._draw_events()
        if count != expected:
            self._fail(f"unexpected X11 draws: {count} instead of {expected}")

    @_bounded
    def read_rgb(self, *, present: int | None = None) -> NDArray[np.uint8]:
        """Return a new uint8 RGB array of shape (height, width, 3).

        Packed BGRX layout and byte length are checked before copying pixels.
        After arming, a successful capture also verifies the present sequence.
        """
        self.check()
        try:
            if present is not None:
                self._wait_draw(present)
            elif self._damage is not None:
                self._fail("missing verified X11 draw sequence")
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
            if (
                depth != 24
                or visual.visual_class != self._X.TrueColor
                or (visual.red_mask, visual.green_mask, visual.blue_mask)
                != (0xFF0000, 0x00FF00, 0x0000FF)
                or pixmap_format.bits_per_pixel != 32
                or pixmap_format.scanline_pad != 32
                or setup.image_byte_order != self._X.LSBFirst
                or len(data) != self.width * self.height * 4
            ):
                self._fail("unsupported X11 image layout; expected 24-bit little-endian BGRX")
            bgra = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 4)
            rgb = bgra[:, :, 2::-1].copy()
            if present is not None:
                # Fence after copying: reject any extra write through capture,
                # even if the resulting bytes would have been identical.
                self._display.sync()
                if self._draw_events():
                    self._fail("unexpected X11 draw during capture")
                if self._closed:
                    raise OSError(self._failure or "game window is closed or invalid")
                self._first_present = None
                self._last_present = present
            return rgb
        except (*self._errors, AttributeError, StopIteration, ValueError, TypeError) as exc:
            if self._closed:
                raise
            self._fail(f"X11 image read failed: {exc}")

    @_bounded
    def apply(self, mask: int) -> None:
        """Apply a valid keyboard mask, releasing old keys before pressing new ones."""
        if self._closed:
            raise OSError("game window is closed or invalid")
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
    width, height = size
    X, display_module, _, error = _xlib()
    connection = display_module.Display(display)
    try:
        matches = []
        root = connection.screen().root
        windows = _descendants(root, error.XError)
        next(windows)  # The root is the desktop, never a candidate.
        for window in windows:
            try:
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

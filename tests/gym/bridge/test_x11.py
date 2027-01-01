import os
import select
import shutil
import socket
import subprocess
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from Xlib import XK

from isaacvision.gym.bridge import x11
from isaacvision.gym.bridge.actions import CANDIDATES, CTRL, ESC, SPACE, E, Q
from isaacvision.gym.config import DEFAULT_CONFIG, load_config

CONFIG = load_config(DEFAULT_CONFIG)
TIMEOUTS = CONFIG.timeouts
XVFB = shutil.which(CONFIG.paths.xvfb)
DEFAULT_SIZE = (854, 480)


class FakeX:
    IsViewable = 2
    ZPixmap = 2
    KeyPress = 2
    KeyRelease = 3
    TrueColor = 4
    LSBFirst = 0


class FakeXError(Exception):
    pass


class FakeWindow:
    def __init__(self, xid=10, width=854, height=480, visible=True):
        self.id = xid
        self.width = width
        self.height = height
        self.visible = visible

    def get_attributes(self):
        return type("Attributes", (), {"map_state": 2 if self.visible else 0, "visual": 7})()

    def get_geometry(self):
        return type("Geometry", (), {"width": self.width, "height": self.height, "depth": 24})()

    def get_image(self, *args):
        data = bytes((0x56, 0x34, 0x12, 0)) * (self.width * self.height)
        return type("Image", (), {"data": data})()

    def query_tree(self):
        return type("Tree", (), {"parent": self, "children": []})()


class FakeDisplay:
    def __init__(self):
        self.window = FakeWindow()
        self.events = []
        self.focus = self.window
        self.closed = False
        self.fail_keycode = None
        self.fail_release = False
        info = type(
            "Info",
            (),
            {
                "image_byte_order": FakeX.LSBFirst,
                "pixmap_formats": [
                    type(
                        "Format",
                        (),
                        {
                            "depth": 24,
                            "bits_per_pixel": 32,
                            "scanline_pad": 32,
                        },
                    )()
                ],
            },
        )()
        self.display = type("ProtocolDisplay", (), {"info": info})()

    def create_resource_object(self, kind, xid):
        assert (kind, xid) == ("window", 10)
        return self.window

    def keysym_to_keycode(self, key):
        return key

    def get_input_focus(self):
        return type("Focus", (), {"focus": self.focus})()

    def sync(self):
        pass

    def grab_server(self):
        pass

    def ungrab_server(self):
        pass

    def close(self):
        self.closed = True


class X11UnitTests(unittest.TestCase):
    def setUp(self):
        self.connection = FakeDisplay()

        class FakeXTest:
            @staticmethod
            def fake_input(display, event, keycode):
                if display.fail_keycode == keycode and event == FakeX.KeyPress:
                    raise FakeXError("injected key press failure")
                if display.fail_release and event == FakeX.KeyRelease:
                    raise FakeXError("injected key release failure")
                display.events.append((event, keycode))

        xlib = patch.object(
            x11,
            "_xlib",
            return_value=(
                FakeX,
                type("DM", (), {"Display": staticmethod(lambda name: self.connection)}),
                FakeXTest,
                type("Errors", (), {"XError": FakeXError}),
            ),
        )
        xlib.start()
        self.addCleanup(xlib.stop)
        self.window = x11.GameWindow(":91", 10, size=DEFAULT_SIZE, timeouts=TIMEOUTS)
        self.addCleanup(self.window.close)

    def test_apply_sends_only_key_differences(self):
        self.window.apply(1)
        self.window.apply(1)
        self.window.apply(3)
        self.assertEqual(
            self.connection.events,
            [
                (FakeX.KeyPress, ord("w")),
                (FakeX.KeyPress, ord("a")),
            ],
        )
        self.window.apply(0)
        self.assertEqual(
            self.connection.events[-2:],
            [
                (FakeX.KeyRelease, ord("a")),
                (FakeX.KeyRelease, ord("w")),
            ],
        )

    def test_invalid_mask_is_rejected(self):
        for mask in (CTRL | 5, SPACE | 48, ESC | 1, ESC | CTRL):
            with self.assertRaises(ValueError):
                self.window.apply(mask)
        self.assertEqual(self.connection.events, [])

    def test_all_actions_send_only_gameplay_keys_and_escape(self):
        for mask in CANDIDATES:
            self.window.apply(mask)
        self.window.release()
        keys = {code for _, code in self.connection.events}
        self.assertNotIn(XK.XK_Tab, keys)
        self.assertEqual(
            keys,
            {ord(k) for k in "wasd qe"}
            | {XK.XK_Left, XK.XK_Right, XK.XK_Up, XK.XK_Down, XK.XK_Control_L, XK.XK_Escape},
        )

    def test_switching_to_and_from_escape_releases_keys_before_pressing_new_keys(self):
        ctrl = XK.string_to_keysym("Control_L")
        esc = XK.string_to_keysym("Escape")
        w = ord("w")
        self.window.apply(1 | CTRL)
        self.window.apply(ESC)
        self.window.apply(ESC)
        self.window.apply(CTRL)
        self.window.release()
        self.assertEqual(
            self.connection.events,
            [
                (FakeX.KeyPress, w),
                (FakeX.KeyPress, ctrl),
                (FakeX.KeyRelease, w),
                (FakeX.KeyRelease, ctrl),
                (FakeX.KeyPress, esc),
                (FakeX.KeyRelease, esc),
                (FakeX.KeyPress, ctrl),
                (FakeX.KeyRelease, ctrl),
            ],
        )

    def test_escape_is_not_pressed_when_control_cannot_be_released(self):
        self.window.apply(CTRL)
        self.connection.fail_release = True
        with self.assertRaises(OSError):
            self.window.apply(ESC)
        self.assertNotIn((FakeX.KeyPress, XK.string_to_keysym("Escape")), self.connection.events)
        with self.assertRaises(OSError):
            self.window.apply(0)

    def test_x11_failure_during_capture_is_terminal(self):
        self.window.apply(1)
        with patch.object(self.connection.window, "get_image", side_effect=FakeXError("BadMatch")):
            with self.assertRaises(OSError):
                self.window.read_rgb()
        self.assertEqual(self.connection.events[-1], (FakeX.KeyRelease, ord("w")))
        with self.assertRaises(OSError):
            self.window.apply(1)

    def test_focus_loss_releases_keys_and_invalidates(self):
        self.window.apply(1)
        self.connection.focus = FakeWindow(11)
        with self.assertRaises(OSError):
            self.window.check()
        self.assertEqual(self.connection.events[-1], (FakeX.KeyRelease, ord("w")))
        with self.assertRaises(OSError):
            self.window.check()

    def test_partial_key_dispatch_failure_releases_new_press(self):
        self.window.apply(CTRL)
        self.connection.fail_keycode = ord("q")
        with self.assertRaises(OSError):
            self.window.apply(CTRL | SPACE | Q)
        self.assertIn((FakeX.KeyPress, ord(" ")), self.connection.events)
        self.assertIn((FakeX.KeyRelease, ord(" ")), self.connection.events)
        self.assertIn((FakeX.KeyRelease, XK.string_to_keysym("Control_L")), self.connection.events)
        with self.assertRaises(OSError):
            self.window.apply(0)

    def test_close_is_idempotent_and_releases_keys(self):
        self.window.apply(1)
        self.window.close()
        self.window.close()
        self.assertTrue(self.connection.closed)
        self.assertEqual(self.connection.events[-1], (FakeX.KeyRelease, ord("w")))

    def test_key_release_failure_is_reported_and_invalidates(self):
        self.window.apply(1)
        self.connection.fail_release = True
        with self.assertRaisesRegex(OSError, "failed to release"):
            self.window.release()
        with self.assertRaises(OSError):
            self.window.apply(0)

    def test_read_rgb_uses_bgrx_buffer(self):
        visual = type(
            "Visual",
            (),
            {
                "visual_id": 7,
                "visual_class": FakeX.TrueColor,
                "red_mask": 0xFF0000,
                "green_mask": 0x00FF00,
                "blue_mask": 0x0000FF,
            },
        )()
        screen = type(
            "Screen",
            (),
            {
                "allowed_depths": [type("Depth", (), {"depth": 24, "visuals": [visual]})()],
            },
        )()
        self.connection.screen = lambda: screen
        pixels = self.window.read_rgb()
        self.assertEqual(pixels.shape, (480, 854, 3))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(tuple(pixels[0, 0]), (0x12, 0x34, 0x56))

    def test_size_mismatch_rejects_and_releases_keys(self):
        self.window.apply(1)
        self.connection.window.width -= 1
        with self.assertRaisesRegex(OSError, "requested size"):
            self.window.check()
        self.assertEqual(self.connection.events[-1], (FakeX.KeyRelease, ord("w")))

    def test_mid_capture_size_change_rejects_and_releases_keys(self):
        self.window.apply(1)
        original = self.connection.window.get_image

        def change_size(*args):
            image = original(*args)
            self.connection.window.width -= 1
            return image

        with patch.object(self.connection.window, "get_image", side_effect=change_size):
            with self.assertRaisesRegex(OSError, "requested size"):
                self.window.read_rgb()
        self.assertEqual(self.connection.events[-1], (FakeX.KeyRelease, ord("w")))

    def test_nonlocal_display_is_rejected(self):
        with self.assertRaises(ValueError):
            x11._require_local_display("remotehost:91")

    def test_arm_rejects_missing_damage_extension_and_releases_keys(self):
        self.window.apply(1)
        with (
            patch.object(self.connection, "has_extension", return_value=False, create=True),
            self.assertRaisesRegex(OSError, "DAMAGE"),
        ):
            self.window.arm_draw(15)
        self.assertEqual(self.connection.events[-1], (FakeX.KeyRelease, ord("w")))
        with self.assertRaises(OSError):
            self.window.read_rgb(present=15)

    def test_arm_rejects_invalid_present(self):
        for present in (True, None, "1", 0, -1, 2**31):
            with self.subTest(present=present):
                window = x11.GameWindow(":91", 10, size=DEFAULT_SIZE, timeouts=TIMEOUTS)
                try:
                    with self.assertRaisesRegex(OSError, "sequence"):
                        window.arm_draw(present)
                finally:
                    window.close()


@unittest.skipUnless(XVFB, "configured Xvfb is not installed")
@unittest.skipUnless(__import__("importlib").util.find_spec("Xlib"), "python-xlib is not installed")
class XvfbEndToEndTests(unittest.TestCase):
    def setUp(self):
        import Xlib.X
        from Xlib import display

        read_fd, write_fd = os.pipe()
        self.process = subprocess.Popen(
            [XVFB, "-displayfd", str(write_fd), "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
            pass_fds=(write_fd,),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self._stop_xvfb)
        os.close(write_fd)
        try:
            ready, _, _ = select.select([read_fd], [], [], 3)
            if not ready:
                self.fail("isolated Xvfb did not become ready")
            number = os.read(read_fd, 32).decode("ascii").strip()
            self.display_name = f":{number}"
        finally:
            os.close(read_fd)
        self.connection = display.Display(self.display_name)
        self.addCleanup(self.connection.close)
        self.root = self.connection.screen().root
        self.window = self.root.create_window(
            0,
            0,
            853,
            479,
            0,
            Xlib.X.CopyFromParent,
            Xlib.X.InputOutput,
            Xlib.X.CopyFromParent,
            background_pixel=0,
        )
        self.window.set_wm_name("Test - Binding of Isaac")
        self.window.map()
        gc = self.window.create_gc(foreground=0x123456)
        self.window.fill_rectangle(gc, 0, 0, 853, 479)
        self.connection.set_input_focus(self.window, Xlib.X.RevertToParent, Xlib.X.CurrentTime)
        self.connection.sync()

    def _stop_xvfb(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def test_discovery_capture_and_xtest_input(self):
        xid = self.window.id
        self.assertEqual(x11.find_game(self.display_name, size=(853, 479)), xid)
        game = x11.GameWindow(self.display_name, xid, size=(853, 479), timeouts=TIMEOUTS)
        image = game.read_rgb()
        self.assertEqual(image.shape, (479, 853, 3))
        self.assertEqual(tuple(image[0, 0]), (0x12, 0x34, 0x56))
        game.apply(1)
        game.release()
        game.close()

    def _game_window(self):
        game = x11.GameWindow(
            self.display_name,
            self.window.id,
            size=(853, 479),
            timeouts=replace(TIMEOUTS, x11=0.1),
        )
        self.addCleanup(game.close)
        return game

    def _paint(self, color, *, window=None, width=853):
        window = self.window if window is None else window
        gc = window.create_gc(foreground=color)
        try:
            window.fill_rectangle(gc, 0, 0, width, 479)
            self.connection.sync()
        finally:
            gc.free()

    def test_committed_capture_counts_identical_draws_and_resets_the_baseline(self):
        game = self._game_window()
        game.arm_draw(43)
        self._paint(0x010203)
        self.assertEqual(tuple(game.read_rgb(present=43)[0, 0]), (1, 2, 3))
        self._paint(0x010203)
        self._paint(0x010203)
        self.assertEqual(tuple(game.read_rgb(present=45)[0, 0]), (1, 2, 3))

        # Loading and reset can draw before the game blocks at the next barrier.
        self._paint(0x334455, width=852)
        self._paint(0x334455)
        game.arm_draw(80)
        self._paint(0x040506)
        self.assertEqual(tuple(game.read_rgb(present=80)[0, 0]), (4, 5, 6))

    def test_first_capture_waits_for_the_bound_window_to_draw(self):
        game = self._game_window()
        game.arm_draw(60)

        def draw_then_wait(*args):
            self._paint(0x040506)
            return select.select(*args)

        with patch.object(x11, "select") as waiter:
            waiter.select.side_effect = draw_then_wait
            self.assertEqual(tuple(game.read_rgb(present=60)[0, 0]), (4, 5, 6))
            waiter.select.assert_called_once()

    def test_arm_reports_a_server_side_subscription_error(self):
        game = self._game_window()
        create = x11.damage.DamageCreate

        def create_on_invalid_drawable(**kwargs):
            kwargs["drawable"] = 0
            return create(**kwargs)

        with (
            patch.object(x11.damage, "DamageCreate", side_effect=create_on_invalid_drawable),
            self.assertRaisesRegex(OSError, "draw setup failed"),
        ):
            game.arm_draw(17)
        with self.assertRaises(OSError):
            game.read_rgb(present=17)

    def test_rejects_invalid_barrier_or_capture_sequence(self):
        for first, read, rearm, message in (
            (None, 15, None, "barrier"),
            (15, 16, None, "first"),
            (15, None, None, "sequence"),
            (15, True, None, "sequence"),
            (15, None, 16, "first"),
        ):
            with self.subTest(first=first, read=read, rearm=rearm):
                game = self._game_window()
                try:
                    if first is not None:
                        game.arm_draw(first)
                    with self.assertRaisesRegex(OSError, message):
                        if rearm is None:
                            game.read_rgb(present=read)
                        else:
                            game.arm_draw(rearm)
                finally:
                    game.close()

    def test_rejects_duplicate_or_excessive_present_after_capture(self):
        for present, rearm in ((20, False), (19, False), (20 + 4097, False), (20, True)):
            with self.subTest(present=present, rearm=rearm):
                game = self._game_window()
                try:
                    game.arm_draw(20)
                    self._paint(0x010203)
                    game.read_rgb(present=20)
                    with self.assertRaisesRegex(OSError, "sequence|interval"):
                        if rearm:
                            game.arm_draw(present)
                        else:
                            game.read_rgb(present=present)
                finally:
                    game.close()

    def test_unrelated_window_cannot_satisfy_the_first_draw(self):
        from Xlib import X

        window = self.root.create_window(
            0, 500, 853, 479, 0, X.CopyFromParent, X.InputOutput, X.CopyFromParent
        )
        window.map()
        self.connection.sync()
        game = self._game_window()
        game.arm_draw(13)
        self._paint(0x010203, window=window)
        with patch.object(game._window, "get_image") as read:
            with self.assertRaisesRegex(OSError, "missing X11 draw: 0 of 1"):
                game.read_rgb(present=13)
            read.assert_not_called()

    def test_missing_draw_does_not_publish_the_latest_pixels(self):
        game = self._game_window()
        game.arm_draw(9)
        self._paint(0x010203)
        game.read_rgb(present=9)
        self._paint(0x040506)
        with patch.object(game._window, "get_image") as read:
            with self.assertRaisesRegex(OSError, "missing X11 draw: 1 of 2"):
                game.read_rgb(present=11)
            read.assert_not_called()
        with self.assertRaises(OSError):
            game.read_rgb()

    def test_extra_or_partial_draw_releases_held_keys(self):
        for widths, message in (((853, 853), "unexpected"), ((852,), "partial")):
            with self.subTest(widths=widths):
                game = self._game_window()
                try:
                    game.arm_draw(122)
                    game.apply(1)
                    for width in widths:
                        self._paint(0x112233, width=width)
                    with self.assertRaisesRegex(OSError, message):
                        game.read_rgb(present=122)
                    w = self.connection.keysym_to_keycode(ord("w"))
                    self.assertFalse(self.connection.query_keymap()[w // 8] & (1 << (w % 8)))
                finally:
                    game.close()

    def test_pending_draw_budget_is_bounded_even_during_rearm(self):
        game = self._game_window()
        game.arm_draw(10)
        self._paint(0x010203)
        game.read_rgb(present=10)
        self._paint(0x040506)
        self._paint(0x040506)
        with (
            patch.object(x11, "_MAX_DRAWS", 1),
            self.assertRaisesRegex(OSError, "too many pending"),
        ):
            game.arm_draw(18)

    def test_draw_during_capture_is_never_published(self):
        game = self._game_window()
        game.arm_draw(12)
        self._paint(0x010203)
        read = game._window.get_image

        def repaint(*args):
            result = read(*args)
            self._paint(0x111111)
            return result

        with (
            patch.object(game._window, "get_image", side_effect=repaint),
            self.assertRaisesRegex(OSError, "during capture"),
        ):
            game.read_rgb(present=12)

    def test_focus_loss_and_restore_during_capture_is_rejected_on_its_own_connection(self):
        from Xlib import X

        game = self._game_window()
        game.arm_draw(12)
        self._paint(0x010203)
        read = game._window.get_image

        def change_focus(*args):
            result = read(*args)
            self.connection.set_input_focus(self.root, X.RevertToParent, X.CurrentTime)
            self.connection.set_input_focus(self.window, X.RevertToParent, X.CurrentTime)
            self.connection.sync()
            return result

        with (
            patch.object(game._window, "get_image", side_effect=change_focus),
            self.assertRaisesRegex(OSError, "foreground game lost"),
        ):
            game.read_rgb(present=12)

    def test_closing_one_capture_leaves_the_other_connection_armed(self):
        first = self._game_window()
        second = self._game_window()
        first.arm_draw(13)
        second.arm_draw(76)
        self._paint(0x112233)
        self.assertEqual(tuple(first.read_rgb(present=13)[0, 0]), (17, 34, 51))
        first.close()
        first.close()
        with self.assertRaises(OSError):
            first.read_rgb(present=14)
        self.assertEqual(tuple(second.read_rgb(present=76)[0, 0]), (17, 34, 51))

    def test_xtest_combination_and_escape_key_states(self):
        from Xlib import X

        game = x11.GameWindow(self.display_name, self.window.id, size=(853, 479), timeouts=TIMEOUTS)
        self.addCleanup(game.close)
        self.window.change_attributes(event_mask=X.KeyPressMask)
        self.connection.sync()
        keycodes = {
            name: self.connection.keysym_to_keycode(XK.string_to_keysym(name))
            for name in ("w", "Left", "Control_L", "space", "q", "e", "Escape")
        }

        def pressed():
            state = self.connection.query_keymap()
            return {name for name, code in keycodes.items() if state[code // 8] & (1 << (code % 8))}

        combo = 1 | 32 | CTRL | SPACE | Q | E
        game.apply(combo)
        self.assertEqual(pressed(), set(keycodes) - {"Escape"})
        game.apply(ESC)
        self.assertEqual(pressed(), {"Escape"})
        presses = [self.connection.next_event() for _ in range(self.connection.pending_events())]
        escape_presses = [
            event
            for event in presses
            if event.type == X.KeyPress and event.detail == keycodes["Escape"]
        ]
        self.assertEqual(len(escape_presses), 1)
        self.assertFalse(escape_presses[0].state & X.ControlMask)
        game.apply(0)
        self.assertEqual(pressed(), set())
        game.apply(combo)
        game.release()
        self.assertEqual(pressed(), set())

    def test_idle_focus_loss_and_restore_cannot_resume_a_held_key(self):
        from Xlib import X

        game = x11.GameWindow(self.display_name, self.window.id, size=(853, 479), timeouts=TIMEOUTS)
        a, b = socket.socketpair()
        with a, b:
            try:
                game.watch(a)
                game.apply(8 | CTRL | E)
                game.arm_draw(11)
                self._paint(0x010203)
                self.connection.set_input_focus(self.root, X.RevertToParent, X.CurrentTime)
                self.connection.set_input_focus(self.window, X.RevertToParent, X.CurrentTime)
                self.connection.sync()
                self.assertTrue(game.interrupted.wait(2))
                state = self.connection.query_keymap()
                for name in ("d", "Control_L", "e"):
                    code = self.connection.keysym_to_keycode(XK.string_to_keysym(name))
                    self.assertFalse(state[code // 8] & (1 << (code % 8)), name)
                with self.assertRaises(OSError):
                    game.apply(8)
                with self.assertRaisesRegex(OSError, "lost"):
                    game.read_rgb(present=11)
            finally:
                game.close()

    def _decorated_game_window(self):
        from Xlib import X

        self.window.configure(width=861, height=513)
        child = self.window.create_window(
            4,
            30,
            853,
            479,
            0,
            X.CopyFromParent,
            X.InputOutput,
            X.CopyFromParent,
            background_pixel=0x112233,
        )
        child.map()
        self.connection.sync()
        return child

    def test_idle_guard_releases_actual_keys_on_socket_eof_while_focus_is_unchanged(self):
        game = x11.GameWindow(self.display_name, self.window.id, size=(853, 479), timeouts=TIMEOUTS)
        a, b = socket.socketpair()
        codes = [self.connection.keysym_to_keycode(k) for k in (XK.XK_d, XK.XK_Up, XK.XK_q)]

        def pressed():
            mapping = self.connection.query_keymap()
            return {code for code in codes if mapping[code // 8] & (1 << (code % 8))}

        with a, b, closing(game):
            game.watch(a)
            game.apply(8 | 16 | Q)
            self.assertEqual(pressed(), set(codes))
            b.shutdown(socket.SHUT_WR)
            self.assertTrue(game.interrupted.wait(2))
            self.assertEqual(self.connection.get_input_focus().focus.id, self.window.id)
            self.assertEqual(pressed(), set())
            with self.assertRaisesRegex(OSError, "disconnected"):
                game.check()
            with self.assertRaises(OSError):
                game.apply(8)

    def test_idle_guard_releases_key_when_inner_window_hides_with_outer_focus(self):
        child = self._decorated_game_window()
        game = x11.GameWindow(self.display_name, child.id, size=(853, 479), timeouts=TIMEOUTS)
        keycode = self.connection.keysym_to_keycode(XK.XK_w)
        a, b = socket.socketpair()
        with a, b, closing(game):
            game.watch(a)
            game.apply(1)
            self.assertTrue(self.connection.query_keymap()[keycode // 8] & (1 << (keycode % 8)))
            child.unmap()
            self.connection.sync()
            self.assertEqual(self.connection.get_input_focus().focus.id, self.window.id)
            self.assertTrue(game.interrupted.wait(2), "guard missed the inner window unmap")
            self.assertFalse(self.connection.query_keymap()[keycode // 8] & (1 << (keycode % 8)))
            b.settimeout(TIMEOUTS.stop)
            self.assertEqual(b.recv(1), b"")
            with self.assertRaises(OSError):
                game.apply(1)

    def test_decorated_wine_window_binds_to_inner_drawable(self):
        child = self._decorated_game_window()
        self.assertEqual(x11.find_game(self.display_name, size=(853, 479)), child.id)
        game = x11.GameWindow(self.display_name, child.id, size=(853, 479), timeouts=TIMEOUTS)
        try:
            self.assertEqual(tuple(game.read_rgb()[0, 0]), (17, 34, 51))
        finally:
            game.close()


@unittest.skipUnless(XVFB, "configured Xvfb is not installed")
class LaunchDisplayTests(unittest.TestCase):
    def test_second_private_server_preserves_the_first_socket_and_cookie(self):
        from Xlib import display, error

        from isaacvision.gym.env import launch

        def connect(root, name):
            with launch._private_authority(root), closing(display.Display(f"unix/{name}")) as conn:
                conn.sync()
                self.assertTrue(conn.has_extension("DAMAGE"))

        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a", Path(temp) / "b"
            a.mkdir()
            b.mkdir()
            with launch._display(a, CONFIG) as (first, _):
                connect(a, first)
                with launch._display(b, CONFIG) as (second, _):
                    self.assertNotEqual(first, second)
                    connect(b, second)
                    connect(a, first)
                    for root, foreign in ((a, second), (b, first)):
                        with self.assertRaises(error.DisplayConnectionError):
                            connect(root, foreign)
                connect(a, first)

    def test_private_display_requires_cookie_and_restores_xauthority(self):
        from Xlib import X, display, error

        from isaacvision.gym.env import launch

        for previously_set in (False, True):
            with (
                self.subTest(previously_set=previously_set),
                tempfile.TemporaryDirectory() as temp,
                patch.dict(os.environ),
            ):
                root = Path(temp)
                old = str(root / "previous.auth") if previously_set else None
                if old is None:
                    os.environ.pop("XAUTHORITY", None)
                else:
                    os.environ["XAUTHORITY"] = old
                os.environ["HOME"] = str(root)

                with launch._display(root, CONFIG) as (name, _):
                    self.assertEqual(os.environ.get("XAUTHORITY"), old)
                    with patch.dict(os.environ):
                        os.environ.pop("XAUTHORITY", None)
                        with (
                            self.assertRaises(error.DisplayConnectionError),
                            closing(display.Display(name)),
                        ):
                            pass

                    width, height = CONFIG.display.size
                    with launch._private_authority(root):
                        conn = display.Display(name)
                    with closing(conn):
                        self.assertEqual(os.environ.get("XAUTHORITY"), old)
                        window = conn.screen().root.create_window(
                            0,
                            0,
                            width,
                            height,
                            0,
                            X.CopyFromParent,
                            X.InputOutput,
                            X.CopyFromParent,
                            background_pixel=0,
                        )
                        window.map()
                        conn.set_input_focus(window, X.RevertToParent, X.CurrentTime)
                        conn.sync()
                        with launch._private_authority(root):
                            game = x11.GameWindow(
                                name, window.id, size=(width, height), timeouts=TIMEOUTS
                            )
                        with closing(game):
                            self.assertEqual(os.environ.get("XAUTHORITY"), old)
                            game.arm_draw(1)
                            gc = window.create_gc(foreground=0x123456)
                            window.fill_rectangle(gc, 0, 0, width, height)
                            conn.sync()
                            self.assertEqual(tuple(game.read_rgb(present=1)[0, 0]), (18, 52, 86))

                self.assertEqual(os.environ.get("XAUTHORITY"), old)


if __name__ == "__main__":
    unittest.main()

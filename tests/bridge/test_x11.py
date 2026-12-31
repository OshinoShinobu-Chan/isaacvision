import os
import select
import shutil
import socket
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from Xlib import XK

from isaacvision.bridge import x11
from isaacvision.bridge.actions import CANDIDATES, CTRL, ESC, SPACE, E, Q
from isaacvision.config import DEFAULT_CONFIG, load_config

TIMEOUTS = load_config(DEFAULT_CONFIG).timeouts
XVFB = shutil.which(load_config().paths.xvfb)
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
            finally:
                game.close()

    def test_decorated_wine_window_binds_to_inner_drawable(self):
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
        self.assertEqual(x11.find_game(self.display_name, size=(853, 479)), child.id)
        game = x11.GameWindow(self.display_name, child.id, size=(853, 479), timeouts=TIMEOUTS)
        try:
            self.assertEqual(tuple(game.read_rgb()[0, 0]), (17, 34, 51))
        finally:
            game.close()


if __name__ == "__main__":
    unittest.main()

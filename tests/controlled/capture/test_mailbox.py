"""Behavior tests for the Wine game's Lua mod-data mailbox protocol."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from isaacvision.controlled.capture.game import Game

_TOKEN = "a" * 64
_OTHER = "b" * 64
_PIXELS = bytes(854 * 480 * 3)


class _FakeClock:
    """Manual monotonic clock that advances only through fake sleeps."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []
        self.on_sleep = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise AssertionError("negative sleep")
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self)


def _response(token: str, body: bytes = b"{}") -> bytes:
    return b"R " + token.encode("ascii") + b"\n" + body + b"\nEND"


def _error(token: str, message: bytes = b"failure") -> bytes:
    return b"E " + token.encode("ascii") + b"\n" + message + b"\nEND"


def _observation(seed: int = 12345, tick: int = 0) -> dict:
    return {
        "seed": seed,
        "tick": tick,
        "players": 1,
        "greedy": False,
        "hud_offset": 1,
        "spawned": [],
        "curses": 0,
        "render_ordinal": 2,
        "hud": {
            "active": [{"item": 0}, {"item": 0}, {"item": 0}],
            "pockets": [{"card": 0, "pill": 0}, {"card": 0, "pill": 0}],
            "trinkets": [0, 0],
            "character": 0,
            "coins": 0,
            "keys": 0,
            "bombs": 0,
        },
    }


def _scene(**changes) -> dict:
    return {
        "seed": 12345,
        "stage": None,
        "room": None,
        "expected": None,
        "commands": [],
        "tick": 0,
    } | changes


class _MailboxTests(unittest.TestCase):
    """Exercise one isolated game's mailbox with local files and a fake clock."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source = root / "source"
        self.scratch = root / "scratch"
        self.wine = root / "wine"
        self.source.mkdir()
        self.scratch.mkdir()
        self.wine.touch()
        self.mailbox = root / "save1.dat"
        self.log_path = root / "log.txt"
        self.log_path.write_bytes(b"")
        self.clock = _FakeClock()
        self.stack = Mock()
        self.game = Game(self.source, self.wine, self.scratch)
        self.game._mailbox = self.mailbox
        self.game._stack = self.stack
        self.game._scratch = self.scratch
        self.game._env = {}
        self.game._identities = {
            "active": set(),
            "collectible": set(),
            "trinket": set(),
            "card": set(),
        }
        self.game.log_path = self.log_path
        self.enterContext(patch(
            "isaacvision.controlled.capture.game.time.monotonic", self.clock.monotonic,
        ))
        self.enterContext(patch(
            "isaacvision.controlled.capture.game.time.sleep", self.clock.sleep,
        ))
        self.enterContext(patch.object(self.game, "_alive"))

    def _request_token(self, data: bytes) -> str:
        self.assertTrue(data.startswith(b"Q "))
        return data.split(b"\n", 1)[0].split(b" ")[1].decode("ascii")

    def _respond_on_sleep(self) -> list[str]:
        tokens: list[str] = []

        def respond(clock) -> None:
            data = self.mailbox.read_bytes()
            if not data.startswith(b"Q "):
                return
            token = self._request_token(data)
            tokens.append(token)
            body = json.dumps(_observation(), separators=(",", ":")).encode("ascii")
            self.mailbox.write_bytes(_response(token, body))

        self.clock.on_sleep = respond
        return tokens

    def test_old_token_error_packet_is_rejected_without_leaking_old_body(self) -> None:
        self.mailbox.write_bytes(_error(_OTHER, b"old failure"))
        with self.assertRaisesRegex(RuntimeError, "mismatched Lua response") as caught:
            self.game._receive(_TOKEN, self.clock.now + 1)
        self.assertNotIn("old failure", str(caught.exception))
        self.assertEqual(self.clock.sleeps, [])

    def test_matching_token_still_requires_one_unambiguous_json_object(self):
        for body in (b'{"a":{"x":1,"x":2}}', b'{"x":NaN}', b'{"x":1e400}', b'[]'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.mailbox.write_bytes(_response(_TOKEN, body))
                self.game._receive(_TOKEN, self.clock.now + 1)

    def test_old_token_error_during_overlay_handshake_is_rejected(self) -> None:
        self.mailbox.write_bytes(_error(_OTHER, b"old overlay failure"))
        with self.assertRaisesRegex(RuntimeError, "unexpected overlay response"):
            self.game._edge(_TOKEN, "P", self.clock.now + 1)
        self.assertEqual(self.clock.sleeps, [])

    def test_progress_only_packets_time_out_without_accepting_result(self) -> None:
        token = _TOKEN.encode("ascii")
        packets = (
            b"W " + token + b'\n{"partial":true}',
            b"B " + token + b'\n{"partial":true}',
            b"S " + token + b" 12345",
            b"G " + token,
            b"H " + token,
            b"A " + token,
        )
        for packet in packets:
            with self.subTest(marker=packet[:1]):
                self.clock.now, self.clock.sleeps = 100.0, []
                self.mailbox.write_bytes(packet)
                with self.assertRaisesRegex(
                        TimeoutError,
                        "Lua capture did not complete; discard this instance"):
                    self.game._receive(_TOKEN, self.clock.now + 0.02)
                self.assertGreaterEqual(self.clock.now, 100.02)
                self.assertTrue(all(delay == 0.005 for delay in self.clock.sleeps))

    def test_progress_packet_then_matching_response_completes(self) -> None:
        self.mailbox.write_bytes(b"W " + _TOKEN.encode("ascii") + b"\n{}")
        self.clock.on_sleep = lambda _clock: self.mailbox.write_bytes(
            _response(_TOKEN, b'{"status":"complete"}'),
        )
        self.assertEqual(
            self.game._receive(_TOKEN, self.clock.now + 1),
            {"status": "complete"},
        )
        self.assertEqual(self.clock.sleeps, [0.005])

    def test_send_atomically_replaces_stale_mailbox(self) -> None:
        self.mailbox.write_bytes(_error(_OTHER, b"stale"))
        request = f"Q {_TOKEN} 12345 - - 0 0\n".encode("ascii")
        self.game._send(request)
        self.assertEqual(self.mailbox.read_bytes(), request)
        self.assertFalse(self.mailbox.with_suffix(".tmp").exists())

    def test_overlay_edge_requires_exact_marker_token(self) -> None:
        token = _TOKEN.encode("ascii")
        self.mailbox.write_bytes(b"W " + token + b"\n{}")
        self.clock.on_sleep = lambda _clock: self.mailbox.write_bytes(b"P " + token)
        self.game._edge(_TOKEN, "P", self.clock.now + 0.05)
        self.assertEqual(self.clock.sleeps, [0.005])

        self.clock.on_sleep = None
        self.clock.now, self.clock.sleeps = 100.0, []
        self.mailbox.write_bytes(b"P " + _OTHER.encode("ascii"))
        with self.assertRaisesRegex(TimeoutError, "overlay handshake timed out at P"):
            self.game._edge(_TOKEN, "P", self.clock.now + 0.01)
        self.assertGreaterEqual(len(self.clock.sleeps), 1)

        self.clock.now, self.clock.sleeps = 100.0, []
        self.mailbox.write_bytes(b"x" * 2**20)
        with self.assertRaisesRegex(RuntimeError, "unexpected overlay response"):
            self.game._edge(_TOKEN, "P", self.clock.now + 1)
        self.assertEqual(self.clock.sleeps, [])

    def test_overlay_key_handshake_orders_key_and_mailbox_messages(self) -> None:
        def run_round(close: bool) -> None:
            token = _TOKEN.encode("ascii")
            self.clock.now, self.clock.sleeps = 100.0, []
            self.game._window = 37
            initial = b"C " if close else b"P "
            self.mailbox.write_bytes(initial + token)
            events = []

            def xdo(*args, **_kwargs):
                if args and args[0] in ("keydown", "keyup"):
                    events.append(args)
                if args and args[0] == "getwindowfocus":
                    return "WINDOW=37\nX=0\nY=0\nWIDTH=854\nHEIGHT=480\nSCREEN=0"
                return ""

            original_send = self.game._send

            def send(data):
                events.append(("send", data))
                original_send(data)

            def respond(_clock):
                data = self.mailbox.read_bytes()
                if data == b"DOWN " + token:
                    marker = b"D " if close else b"U "
                    self.mailbox.write_bytes(marker + token)
                elif close and data == b"UP " + token:
                    self.mailbox.write_bytes(b"V " + token)

            self.clock.on_sleep = respond
            with patch.object(self.game, "_xdo", side_effect=xdo), \
                    patch.object(self.game, "_send", side_effect=send):
                self.game._overlay_key(_TOKEN, "grave", close=close)
            self.clock.on_sleep = None
            self.assertEqual(events, [
                ("keydown", "grave"),
                ("send", b"DOWN " + token),
                ("keyup", "grave"),
                ("send", b"UP " + token),
            ])
            expected = b"V " if close else b"UP "
            self.assertEqual(self.mailbox.read_bytes(), expected + token)

        for close in (False, True):
            with self.subTest(close=close):
                run_round(close)

    def test_overlay_key_releases_key_when_other_side_stalls(self) -> None:
        token = _TOKEN.encode("ascii")
        self.game._window = 37
        self.mailbox.write_bytes(b"P " + token)
        events = []

        def xdo(*args, **_kwargs):
            if args and args[0] in ("keydown", "keyup"):
                events.append(args)
            if args and args[0] == "getwindowfocus":
                return "WINDOW=37\nX=0\nY=0\nWIDTH=854\nHEIGHT=480\nSCREEN=0"
            return ""

        def stall(clock):
            if clock.now < 130:
                clock.now += 31

        self.clock.on_sleep = stall
        with patch.object(self.game, "_xdo", side_effect=xdo), \
                self.assertRaisesRegex(TimeoutError, "overlay handshake timed out at U"):
            self.game._overlay_key(_TOKEN, "grave")
        self.assertEqual(events, [("keydown", "grave"), ("keyup", "grave")])
        self.assertEqual(self.mailbox.read_bytes(), b"DOWN " + token)

    def test_capture_handoffs_request_result_and_ack_across_scenes(self) -> None:
        tokens: list[str] = []
        sent: list[bytes] = []
        original_send = self.game._send

        def send(data):
            sent.append(data)
            original_send(data)

        def respond(clock) -> None:
            data = self.mailbox.read_bytes()
            if not data.startswith(b"Q "):
                return
            token = self._request_token(data)
            tokens.append(token)
            body = json.dumps(_observation(), separators=(",", ":")).encode("ascii")
            self.mailbox.write_bytes(_response(token, body))

        self.clock.on_sleep = respond
        with patch.object(self.game, "_focus", return_value=37), \
                patch(
                    "isaacvision.controlled.capture.game.subprocess.run",
                    return_value=SimpleNamespace(stdout=_PIXELS),
                ), \
                patch.object(self.game, "_send", side_effect=send):
            first_pixels, first = self.game.capture(_scene())
            self.assertEqual(self.mailbox.read_bytes(), b"ACK")
            second_pixels, second = self.game.capture(_scene())
        self.assertEqual((first_pixels, second_pixels), (_PIXELS, _PIXELS))
        self.assertEqual((first["binding"], second["binding"]), ("unbound", "unbound"))
        self.assertEqual(len(sent), 4)
        self.assertEqual((sent[1], sent[3]), (b"ACK", b"ACK"))
        first_token = self._request_token(sent[0])
        second_token = self._request_token(sent[2])
        self.assertRegex(first_token, r"^[0-9a-f]{64}$")
        self.assertRegex(second_token, r"^[0-9a-f]{64}$")
        self.assertNotEqual(first_token, second_token)
        self.assertEqual(tokens, [first_token, second_token])
        self.assertEqual(self.mailbox.read_bytes(), b"ACK")
        self.assertFalse(self.mailbox.with_suffix(".tmp").exists())
        self.stack.close.assert_not_called()

    def test_capture_recovers_after_stale_token_error_packet(self) -> None:
        sent: list[bytes] = []
        original_send = self.game._send
        attempt = 0

        def send(data):
            sent.append(data)
            original_send(data)

        def respond(clock) -> None:
            nonlocal attempt
            data = self.mailbox.read_bytes()
            if not data.startswith(b"Q "):
                return
            attempt += 1
            if attempt == 1:
                self.mailbox.write_bytes(_error(_OTHER, b"old failure"))
                return
            token = self._request_token(data)
            body = json.dumps(_observation(), separators=(",", ":")).encode("ascii")
            self.mailbox.write_bytes(_response(token, body))

        self.clock.on_sleep = respond
        with patch.object(self.game, "_focus", return_value=37), \
                patch(
                    "isaacvision.controlled.capture.game.subprocess.run",
                    return_value=SimpleNamespace(stdout=_PIXELS),
                ), \
                patch.object(self.game, "_send", side_effect=send):
            with self.assertRaisesRegex(RuntimeError, "mismatched Lua response"):
                self.game.capture(_scene())
            self.assertEqual(
                self.mailbox.read_bytes(), _error(_OTHER, b"old failure"),
            )
            self.stack.close.assert_not_called()
            pixels, obs = self.game.capture(_scene())
        self.assertEqual(pixels, _PIXELS)
        self.assertEqual(obs["binding"], "unbound")
        self.assertEqual(len(sent), 3)
        self.assertTrue(sent[1].startswith(b"Q "))
        self.assertEqual(sent[2], b"ACK")
        self.assertEqual(self.mailbox.read_bytes(), b"ACK")
        self.assertEqual(self.stack.close.call_count, 0)
        self.assertNotEqual(
            self._request_token(sent[0]), self._request_token(sent[1]),
        )

    def test_capture_timeout_with_progress_only_discards_instance_without_ack(self) -> None:
        sent: list[bytes] = []
        original_send = self.game._send

        def send(data):
            sent.append(data)
            original_send(data)

        def stall(clock) -> None:
            data = self.mailbox.read_bytes()
            if data.startswith(b"Q "):
                token = self._request_token(data).encode("ascii")
                self.mailbox.write_bytes(b"W " + token + b'\n{"partial":true}')
                clock.now += 30

        self.clock.on_sleep = stall
        with patch.object(self.game, "_focus", return_value=37), \
                patch(
                    "isaacvision.controlled.capture.game.subprocess.run",
                    return_value=SimpleNamespace(stdout=_PIXELS),
                ), \
                patch.object(self.game, "_send", side_effect=send):
            with self.assertRaisesRegex(
                    TimeoutError,
                    "Lua capture did not complete; discard this instance"):
                self.game.capture(_scene())
            self.assertEqual(len(sent), 1)
            token = self._request_token(sent[0]).encode("ascii")
            self.assertEqual(
                self.mailbox.read_bytes(), b"W " + token + b'\n{"partial":true}',
            )
            self.stack.close.assert_called_once_with()
            self.assertIsNone(self.game._stack)
            with self.assertRaisesRegex(RuntimeError, "game is not running"):
                self.game.capture(_scene())
            self.assertEqual(len(sent), 1)
            self.assertFalse(self.mailbox.with_suffix(".tmp").exists())

    def test_capture_ack_releases_lua_even_when_capture_fails_after_result(self) -> None:
        self._respond_on_sleep()
        sent: list[bytes] = []
        original_send = self.game._send

        def send(data):
            sent.append(data)
            original_send(data)

        with patch.object(self.game, "_focus", side_effect=RuntimeError("focus lost")), \
                patch.object(self.game, "_send", side_effect=send), \
                self.assertRaisesRegex(RuntimeError, "focus lost"):
            self.game.capture(_scene())
        self.assertEqual(len(sent), 2)
        self._request_token(sent[0])
        self.assertEqual(sent[1], b"ACK")
        self.assertEqual(self.mailbox.read_bytes(), b"ACK")
        self.assertFalse(self.mailbox.with_suffix(".tmp").exists())

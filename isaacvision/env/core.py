"""RGB-only Gymnasium adapter derived from isaac-rl (see THIRD_PARTY.md)."""

from __future__ import annotations

import re
import select
import socket
from time import monotonic_ns
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

from ..bridge.actions import validate_mask
from ..bridge.protocol import decode_frame, game_seed, read_packet
from ..config import validate_size

if TYPE_CHECKING:
    from ..bridge.x11 import GameWindow
    from ..diagnostics.replay import Recorder


class IsaacEnv(gym.Env):
    """Drive a single local J835 game, one input per logical update.

    Notes:
        The caller owns the game process and the optional diagnostic recorder.
        This environment owns the accepted socket and bound window. Calls must
        be serialized. Only the action comparison may try unverified candidates.
        A lost or interrupted session requires closing and starting a fresh one.
        Rewards are zero. A terminal or interrupted step with no new RGB
        returns the last frame with ``valid=False`` and never records it twice.

    Attributes:
        instance (str): Unique 32-character lowercase hexadecimal instance ID.
        control (str): ``mod`` or foreground ``keyboard``.
        isolation (dict): Local display, listener port and private prefix identifier
            set by the launcher. Empty for an externally supplied test transport.
        allowed (frozenset[int]): Masks approved for this session by the launcher.
        action_space (gym.spaces.Discrete): Eight-bit encoding; ``allowed`` restricts it.
        observation_space (gym.spaces.Box): Native (height, width, 3) uint8 RGB.
    """

    def __init__(
        self,
        window: GameWindow,
        conn: socket.socket,
        instance: str,
        *,
        control: str,
        allowed,
        timeout: float,
        recorder: Recorder | None = None,
    ):
        super().__init__()
        if not re.fullmatch("[a-f0-9]{32}", instance) or control not in ("mod", "keyboard"):
            raise ValueError("invalid instance or controller")
        if type(timeout) not in (int, float) or not 0 < timeout <= 30:
            raise ValueError("invalid timeout")
        width, height = validate_size(window.width, window.height)
        self.instance, self.control = instance, control
        self.isolation = {}
        self.allowed = frozenset(map(validate_mask, allowed))
        self.action_space = gym.spaces.Discrete(256)
        self.observation_space = gym.spaces.Box(0, 255, (height, width, 3), dtype=np.uint8)
        self._window, self._conn, self._timeout = window, conn, timeout
        self._recorder = recorder
        self._state = self._image = None
        self._closed = self._ended = False
        self._run = self._ready = 0

    def _read(self):
        return read_packet(self._conn, self.instance, self._timeout)

    def _send(self, text):
        self._conn.settimeout(self._timeout)
        self._conn.sendall((text + "\n").encode("ascii"))

    def _record(self, info, image=None):
        if self._recorder is not None:
            self._recorder.append(info, image)

    def _identity(self):
        return dict(instance=self.instance, segment=f"{self.instance}:{self._run}")

    def _boundary(self, kind, reason, **details):
        event = dict(kind=kind, reason=reason, at_ns=monotonic_ns(), **self._identity(), **details)
        if self._state is not None:
            event.update(
                source_ready_ns=self._ready,
                source_tick=self._state["tick"],
                source_present=self._state["present"],
            )
        self._ended = True
        self._record(event)

    def _capture(self, state, info):
        rgb = self._window.read_rgb()
        ready = monotonic_ns()
        if not self.observation_space.contains(rgb):
            raise ValueError("unexpected game pixels")
        info.update(
            state=state.copy(),
            ready_ns=ready,
            identical_pixels=self._image is not None and np.array_equal(rgb, self._image),
        )
        self._record(info, rgb)
        self._state, self._image, self._ready = state, rgb, ready
        return rgb.copy()

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("start a fresh authorized session")
        if options:
            raise ValueError("no reset options; use a J835 numeric seed")
        requested = game_seed(seed) if seed is not None else None
        super().reset(seed=seed)
        if requested is None:
            requested = game_seed(int(self.np_random.integers(1, 2**32)))
        try:
            self._window.release()
            self._window.check()
            if self._state is not None and not self._ended:
                self._boundary("close", "reset", terminated=False, truncated=True)
            if not self._run:
                hello = self._read()
                if len(hello) != 3 or hello[0] != "READY" or hello[2] != self.control:
                    raise ValueError("unexpected game handshake")
                self._run = int(hello[1])
                if self._run <= 0:
                    raise ValueError("invalid initial run")
            self._image = self._state = None
            self._send("RESET " + requested)
            state = decode_frame(self._read(), requested)
            if (
                state["run"] != self._run + 1
                or state["step"] != 0
                or not state["controls"]
                or state["queried"]
                or state["received"]
                or state["interim_queried"]
                or state["input_tick"]
                or state["pressed_queried"]
                or state["character"] != 0
            ):
                raise ValueError("reset did not yield a clean new run")
            self._run, self._ended = state["run"], False
            info = dict(kind="reset", seed=requested, **self._identity())
            return self._capture(state, info), info
        except (OSError, ValueError, RuntimeError) as exc:
            try:
                self._boundary(
                    "fault",
                    str(exc),
                    phase="reset",
                    requested_seed=requested,
                    error_type=type(exc).__name__,
                    truncated=True,
                )
            finally:
                self.close()
            raise

    def observe(self):
        """Return a private copy of the last complete RGB frame."""
        if self._image is None:
            raise RuntimeError("no current observation")
        return self._image.copy()

    def get_state(self):
        """Return game-side diagnostics, kept separate from policy observations."""
        if self._state is None:
            raise RuntimeError("no current state")
        return self._state.copy()

    def step(self, action):
        old = self.get_state()
        if self._ended:
            raise RuntimeError("reset required")
        mask = validate_mask(action)
        if mask not in self.allowed:
            raise ValueError("unverified action; run the action comparison first")
        info = dict(
            kind="step",
            **self._identity(),
            source_ready_ns=self._ready,
            source_tick=old["tick"],
            source_present=old["present"],
            proposed=mask,
            selected=mask,
            selected_ns=monotonic_ns(),
            terminated=False,
            truncated=False,
        )
        try:
            self._window.check()
            if select.select([self._conn], [], [], 0)[0]:
                raise ConnectionError("disconnected or unsolicited game response before step")
            if self.control == "keyboard":
                self._window.apply(mask)
                info.update(dispatched=mask, dispatched_ns=monotonic_ns())
            self._send(f"STEP {old['step'] + 1} {mask}")
            if self.control == "mod":
                info.update(dispatched=mask, dispatched_ns=monotonic_ns())
            reply = self._read()
            info["response_ns"] = monotonic_ns()
            if reply[0] == "END":
                if (
                    len(reply) != 4
                    or int(reply[1]) != self._run
                    or int(reply[2]) != old["step"] + 1
                    or reply[3] not in ("death", "ending")
                ):
                    raise ValueError("stale or invalid terminal event")
                self._window.release()
                self._ended = True
                info.update(
                    kind="close", valid=False, paired=False, reason=reply[3], terminated=True
                )
                self._record(info)
                return self.observe(), 0.0, True, False, info
            state = decode_frame(reply, old["seed"])
            if (
                state["run"] != self._run
                or state["step"] != old["step"] + 1
                or state["character"] != old["character"]
            ):
                raise ValueError("foreign or stale step")
            dropped = state["tick"] - old["tick"] - 1
            if dropped < 0 or state["present"] <= old["present"]:
                raise ValueError("out-of-order update or render")
            paired = (
                dropped == 0
                and state["input_tick"] == state["tick"]
                and state["queried"] == state["interim_queried"] == 255
                and bool(state["controls"])
                and state["present"] == old["present"] + 2
            )
            valid = (
                paired
                and state["received"] == mask
                and state["interim_received"] == old["received"]
                and state["pressed_received"] == mask & state["pressed_queried"]
            )
            info.update(
                received=state["received"],
                paired=paired,
                valid=valid,
                dropped=dropped,
                intervening_renders=state["present"] - old["present"] - 1,
            )
            if not valid:
                info["reason"] = "input_mismatch" if paired else "unpaired"
                info["truncated"] = True
            frame = self._capture(state, info)
            if not valid:
                # Preserve evidence but never let a quarantined image become
                # the source of another decision.
                self._close_truncated(info)
            return frame, 0.0, False, not valid, info
        except (OSError, ValueError, RuntimeError) as exc:
            frame = self.observe()
            self._ended = True
            info.update(
                kind="fault",
                reason=str(exc),
                error_type=type(exc).__name__,
                valid=False,
                paired=False,
                truncated=True,
                at_ns=monotonic_ns(),
            )
            try:
                self._record(info)
            finally:
                self._close_truncated(info)
            return frame, 0.0, False, True, info

    def _close_truncated(self, info):
        try:
            self.close()
        except OSError as exc:
            # Closing clears the observation, even if the X connection has gone.
            # Report the cleanup error without losing the original truncation.
            info["close_error"] = str(exc)

    def takeover(self):
        """Stop dispatch and end this session before handing over control."""
        if not self._closed:
            try:
                self._window.release()
                self._boundary("fault", "takeover", terminated=False, truncated=True)
            finally:
                self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._window.close()
            if self._state is not None and not self._ended:
                self._boundary("close", "closed", terminated=False, truncated=True)
        finally:
            self._state = self._image = None
            self._conn.close()

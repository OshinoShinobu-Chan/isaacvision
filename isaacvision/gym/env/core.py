"""RGB-only Gymnasium adapter derived from isaac-rl (see THIRD_PARTY.md)."""

from __future__ import annotations

import re
import select
import socket
from time import monotonic, monotonic_ns
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

from ..admission.session import RunVerifier, split_scope
from ..bridge.actions import ESC, validate_mask
from ..bridge.protocol import (
    check_arrival,
    check_departure,
    check_step,
    decode_frame,
    game_seed,
    held_mask,
    read_packet,
)
from ..config import validate_size

if TYPE_CHECKING:
    from ..bridge.x11 import GameWindow
    from ..diagnostics.replay import Recorder

_DOORS = frozenset(map(str, range(-1, 8)))


class IsaacEnv(gym.Env):
    """Drive a single local J835 game, with explicit pause and resume steps.

    Notes:
        The caller owns the game process and the optional diagnostic recorder.
        This environment owns the accepted socket and bound window. Calls must
        be serialized. Only the action comparison may try unverified candidates.
        The launcher supplies a verifier for both controls. Only a standalone
        test transport can omit native local-save evidence.
        A lost or interrupted session requires closing and starting a fresh one.
        Esc toggles the native menu. While paused, only Esc, observation,
        reset and shutdown are available. Resume advances one neutral update.
        A confirmed crossing returns the first neutral observation in a new
        segment. It is neither a labelled action nor an episode termination.
        Rewards are zero. A terminal or interrupted step with no new RGB
        returns the last frame with ``valid=False`` and never records it twice.

    Attributes:
        instance (str): Unique 32-character lowercase hexadecimal instance ID.
        control (str): ``mod`` or foreground ``keyboard``.
        isolation (dict): Local display, listener port, prefix and save identifiers
            set by the launcher. Empty for an externally supplied test transport.
        allowed (frozenset[int]): Masks approved for this session by the launcher.
        action_space (gym.spaces.Discrete): 13-bit encoding; ``allowed`` restricts it.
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
        pause_renders: int,
        comparison: bool = False,
        recorder: Recorder | None = None,
        verifier: RunVerifier | None = None,
    ):
        super().__init__()
        if not re.fullmatch("[a-f0-9]{32}", instance) or control not in ("mod", "keyboard"):
            raise ValueError("invalid instance or controller")
        if type(timeout) not in (int, float) or not 0 < timeout <= 30:
            raise ValueError("invalid timeout")
        if type(pause_renders) is not int or not 2 <= pause_renders <= 120:
            raise ValueError("invalid pause render count")
        self._pause_renders = pause_renders
        self._comparison = comparison is True
        self._verifier = verifier
        self._controller = None
        width, height = validate_size(window.width, window.height)
        self.instance, self.control = instance, control
        self.isolation = {}
        self.allowed = frozenset(map(validate_mask, allowed))
        self.action_space = gym.spaces.Discrete(ESC << 1)
        self.observation_space = gym.spaces.Box(0, 255, (height, width, 3), dtype=np.uint8)
        self._window, self._conn, self._timeout = window, conn, timeout
        self._recorder = recorder
        self._state = self._image = None
        self._closed = self._ended = False
        self._run = self._ready = self._part = 0
        self._deadline = None

    def _remaining(self):
        if self._deadline is None:
            return self._timeout
        left = self._deadline - monotonic()
        if left <= 0:
            raise TimeoutError("game response deadline")
        return left

    def _read(self):
        return read_packet(self._conn, self.instance, self._remaining())

    def _wait_for(self, run, step, packet_type):
        try:
            return self._read()
        except TimeoutError as exc:
            # Step faults expose only the message. Preserve the original exception
            # for reset (step zero), where the caller can inspect its notes.
            if step:
                raise TimeoutError(f"{exc} (waiting_for={packet_type})") from exc
            exc.add_note(f"control={self.control} run={run} step={step} waiting_for={packet_type}")
            raise

    def _send(self, text):
        self._conn.settimeout(self._remaining())
        self._conn.sendall((text + "\n").encode("ascii"))

    def _frame(self, reply, seed):
        if self._verifier is None:
            return decode_frame(reply, seed), None
        scope, payload = split_scope(reply)
        state = decode_frame(payload, seed)
        if scope["controller"] != self._controller or any(
            scope[key] != state[key] for key in ("seed", "tick", "character", "paused", "controls")
        ):
            raise ValueError("admission data and game frame disagree")
        return state, scope

    def _record(self, info, image=None):
        if self._recorder is not None:
            self._recorder.append(info, image)

    def _identity(self):
        suffix = f":{self._part}" if self._part else ""
        return dict(instance=self.instance, segment=f"{self.instance}:{self._run}{suffix}")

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
        rgb = self._window.read_rgb(present=state["present"])
        ready = monotonic_ns()
        if not self.observation_space.contains(rgb):
            raise ValueError("unexpected game pixels")
        info.update(
            state=state.copy(),
            ready_ns=ready,
            identical_pixels=self._image is not None and np.array_equal(rgb, self._image),
        )
        self._record(info, None if state["paused"] else rgb)
        self._state, self._image, self._ready = state, rgb, ready
        return rgb.copy()

    def _first_draw(self, run, step, seed, *, arrival_tick=None, marker=None):
        """Match the pre-swap barrier to the post-swap receipt before reading pixels."""
        if marker is None:
            marker = self._wait_for(run, step, "DRAW")
        if len(marker) != 5 or marker[:3] != ["DRAW", str(run), str(step)]:
            raise ValueError("missing or stale draw barrier")
        tick, present = map(int, marker[3:])
        if (
            marker[3:] != [str(tick), str(present)]
            or not 10 <= tick < 2**31
            or not 0 < present < 2**31
            or (arrival_tick is not None and tick != arrival_tick)
        ):
            raise ValueError("invalid draw barrier")
        self._window.arm_draw(present)
        self._send(f"ARMED {run} {step} {tick} {present}")
        packet_type = "FRAME" if arrival_tick is None else "ARRIVE"
        packet = self._wait_for(run, step, packet_type)
        header = None
        if arrival_tick is not None:
            if len(packet) < 5 or packet[0] != "ARRIVE" or packet[3] not in _DOORS:
                raise ValueError("missing room arrival")
            header, packet = packet[:4], packet[4:]
        state, scope = self._frame(packet, seed)
        if (state["run"], state["step"], state["tick"], state["present"]) != (
            run,
            step,
            tick,
            present,
        ):
            raise ValueError("observation does not match its X11 draw barrier")
        return state, scope, header

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("start a fresh session")
        if options is not None and type(options) is not dict:
            raise ValueError("reset options must be a dictionary or None")
        if options and not (
            self._comparison
            and options.keys() == {"comparison_items"}
            and options["comparison_items"] is True
        ):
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
            self._deadline = monotonic() + self._timeout
            cold_start = None
            if not self._run:
                hello = self._wait_for(1, 0, "READY")
                if self._verifier is not None:
                    scope, hello = split_scope(hello)
                    if hello != ["READY", "1", self.control]:
                        raise ValueError("expected a fresh J835 admission handshake")
                    cold_start = self._verifier.confirm(1, scope)
                    self._controller = scope["controller"]
                if len(hello) != 3 or hello[0] != "READY" or hello[2] != self.control:
                    raise ValueError("unexpected game handshake")
                self._run = int(hello[1])
                if self._run <= 0:
                    raise ValueError("invalid initial run")
            self._image = self._state = None
            self._send(("RESET_ITEMS " if options else "RESET ") + requested)
            state, scope, _ = self._first_draw(self._run + 1, 0, requested)
            if (
                state["run"] != self._run + 1
                or state["step"] != 0
                or not state["controls"]
                or state["queried"]
                or state["received"]
                or state["interim_queried"]
                or state["input_tick"]
                or state["pressed_queried"]
                or state["triggered_queried"]
                or state["buttons"]
                or state["held_shoot"]
                or state["frozen_renders"]
                or state["paused"]
                or state["character"] != 0
            ):
                raise ValueError("reset did not yield a clean new run")
            self._run, self._ended = state["run"], False
            self._part = 0
            info = dict(kind="reset", seed=requested, paused=False, **self._identity())
            if self._verifier is not None:
                if cold_start is not None:
                    info["cold_start"] = cold_start
                info["admission"] = self._verifier.confirm(self._run, scope)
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
        finally:
            self._deadline = None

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

    def _escape(self, old, info):
        """Release Esc only after J835 observes the edge; share one response deadline."""
        reply = self._wait_for(self._run, old["step"] + 1, "ESC")
        expected = ["ESC", str(self._run), str(old["step"] + 1), str(old["tick"])]
        if len(reply) != 5 or reply[:4] != expected:
            raise ValueError("missing or stale Esc acknowledgement")
        present = int(reply[4])
        if not old["present"] < present < 2**31 or str(present) != reply[4]:
            raise ValueError("invalid Esc render sequence")
        info.update(escape_present=present, transition="resume" if old["paused"] else "pause")
        self._window.release()
        self._send(f"RELEASE {old['step'] + 1}")
        return self._wait_for(self._run, old["step"] + 1, "FRAME")

    def _finish(self, old, reply, info):
        """Require a native end for this in-flight action. Never publish a second RGB."""
        if (
            len(reply) != 4
            or reply[:3] != ["END", str(self._run), str(old["step"] + 1)]
            or reply[3] not in ("death", "ending")
            or ("dying_tick" in info and reply[3] != "death")
        ):
            raise ValueError("stale or invalid terminal event")
        self._window.release()
        self._ended = True
        info.update(
            kind="close",
            valid=False,
            paired=False,
            reason=reply[3],
            terminated=True,
            at_ns=monotonic_ns(),
        )
        self._record(info)
        return self.observe(), 0.0, True, False, info

    def _cross(self, old, reply, info):
        """Release input at the source and verify the first neutral destination draw."""
        self._window.release()
        if len(reply) < 3 or info["selected"] == ESC or reply[1] not in _DOORS:
            raise ValueError("unexpected transition trigger")
        leave = int(reply[1])
        edge, scope = self._frame(reply[2:], old["seed"])
        info.update(departure=edge, released_ns=monotonic_ns())
        if scope is not None:
            info["departure_scope"] = scope
        # LeaveDoor can still reflect the previous door on an ordinary descent.
        # Only accept suppressed direction queries if a real level change follows.
        check_departure(old, edge, info["selected"], level_candidate=True)
        self._send(f"NEUTRAL {edge['run']} {edge['step']}")
        marker = self._wait_for(edge["run"], edge["step"], "DRAW/END")
        if marker[0] == "END":
            return self._finish(old, marker, info)
        state, scope, arrival = self._first_draw(
            edge["run"], edge["step"], old["seed"], arrival_tick=edge["tick"] + 1, marker=marker
        )
        room_at, level_at, enter = map(int, arrival[1:])
        kind = "level" if level_at else "room"
        if (
            arrival[1:3] != [str(room_at), str(level_at)]
            or not edge["present"] < room_at < state["present"]
            or (level_at and not room_at <= level_at < state["present"])
            or (not level_at and (leave < 0 or enter < 0))
        ):
            raise ValueError("inconsistent room event timing or door slots")
        check_arrival(edge, state, kind)
        # Construct the success record separately. A failed capture must leave
        # the original source segment intact, including in the fault record.
        accepted = dict(
            info,
            transition=kind,
            room_present=room_at,
            level_present=level_at or None,
            leave_slot=leave,
            enter_slot=enter,
            arrival_ns=monotonic_ns(),
            next_segment=f"{self.instance}:{self._run}:{self._part + 1}",
            received=held_mask(edge) if edge["queried"] else None,
            paused=False,
            valid=False,
            paired=False,
            training_eligible=False,
            intervening_renders=state["present"] - old["present"] - 1,
        )
        if scope is not None:
            accepted["scope"] = scope
        frame = self._capture(state, accepted)
        self._part += 1
        return frame, 0.0, False, False, accepted

    def step(self, action):
        old = self.get_state()
        if self._ended:
            raise RuntimeError("reset required")
        mask = validate_mask(action)
        if mask not in self.allowed:
            raise ValueError("unverified action; run the action comparison first")
        if old["paused"] and mask != ESC:
            raise ValueError("game is paused; use Esc to resume or reset the episode")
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
            self._deadline = monotonic() + self._timeout
            physical = self.control == "keyboard" or mask == ESC
            if physical:
                self._window.apply(mask)
                info.update(dispatched=mask, dispatched_ns=monotonic_ns())
            self._send(f"STEP {old['step'] + 1} {mask}")
            if not physical:
                info.update(dispatched=mask, dispatched_ns=monotonic_ns())
            reply = (
                self._escape(old, info)
                if mask == ESC
                else self._wait_for(self._run, old["step"] + 1, "FRAME")
            )
            info["response_ns"] = monotonic_ns()
            if reply[0] == "CROSS":
                return self._cross(old, reply, info)
            if reply[0] == "DYING":
                if reply != ["DYING", str(self._run), str(old["step"] + 1), str(old["tick"] + 1)]:
                    raise ValueError("stale or invalid death notice")
                self._window.release()
                info.update(dying_tick=old["tick"] + 1, released_ns=monotonic_ns())
                self._send(f"NEUTRAL {self._run} {old['step'] + 1}")
                end = self._wait_for(self._run, old["step"] + 1, "END")
                return self._finish(old, end, info)
            if reply[0] == "END":
                return self._finish(old, reply, info)
            state, _ = self._frame(reply, old["seed"])
            if (
                state["run"] != self._run
                or state["step"] != old["step"] + 1
                or state["character"] != old["character"]
                or state["stage"] != old["stage"]
                or state["room"] != old["room"]
            ):
                raise ValueError("foreign or stale step")
            entering_pause = mask == ESC and not old["paused"]
            dropped = state["tick"] - old["tick"] - int(not entering_pause)
            if dropped < 0 or state["present"] <= old["present"]:
                raise ValueError("out-of-order update or render")
            if mask == ESC:
                after_edge = state["present"] - info["escape_present"]
                if after_edge < (self._pause_renders if entering_pause else 1):
                    raise ValueError("invalid Esc transition timing")
            paired, valid = check_step(old, state, mask, self._pause_renders)
            info.update(
                received=ESC if mask == ESC else held_mask(state),
                paused=bool(state["paused"]),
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
        finally:
            self._deadline = None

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

"""RGB Gymnasium adapter derived from isaac-rl (see THIRD_PARTY.md)."""

from __future__ import annotations

import select
import socket
from collections.abc import Iterable
from copy import deepcopy
from time import monotonic, monotonic_ns
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from ..admission.session import RunVerifier, split_scope
from ..bridge.actions import ESC, validate_mask
from ..bridge.protocol import (
    Frame,
    check_arrival,
    check_departure,
    check_step,
    clean_reset,
    decode_frame,
    encode_seed,
    game_seed,
    held_mask,
    read_packet,
)
from ..bridge.scene import Placement, decode_scene
from ..config import Control
from ..observation import PublicView
from ..observation.public import decode_hud

if TYPE_CHECKING:
    from ..bridge.x11 import GameWindow
    from ..diagnostics.replay import Recorder

_DOORS = frozenset(map(str, range(-1, 8)))


class IsaacEnv(gym.Env[NDArray[np.uint8], np.int64]):
    """Drive a single local J835 game, with explicit pause and resume steps.

    Notes:
        Use open_game() for a live session. The launcher supplies validated
        settings, a bound window and the action set for this controller.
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
        control: Control,
        allowed: Iterable[int],
        timeout: float,
        pause_renders: int,
        comparison: bool = False,
        recorder: Recorder | None = None,
        verifier: RunVerifier | None = None,
        public_hud: bool = False,
        scenario: bool = False,
    ) -> None:
        super().__init__()
        width, height = window.width, window.height
        self.allowed = frozenset(allowed)
        self._pause_renders = pause_renders
        self._comparison = comparison
        self._verifier = verifier
        self._controller = None
        self._public_hud, self._scenario = public_hud, scenario
        self._placement: Placement | None = None
        self._draw = self._view = self._audit = None
        self.instance, self.control = instance, control
        self.isolation: dict[str, str | int] = {}
        self.action_space = gym.spaces.Discrete(ESC << 1)
        self.observation_space = gym.spaces.Box(0, 255, (height, width, 3), dtype=np.uint8)
        self._window, self._conn, self._timeout = window, conn, timeout
        self._recorder = recorder
        self._state: Frame | None = None
        self._image: NDArray[np.uint8] | None = None
        self._closed = self._ended = False
        self._run = self._ready = self._part = 0
        self._deadline: float | None = None

    def _remaining(self) -> float:
        if self._deadline is None:
            return self._timeout
        left = self._deadline - monotonic()
        if left <= 0:
            raise TimeoutError("game response deadline")
        return left

    def _read(self) -> list[str]:
        return read_packet(self._conn, self.instance, self._remaining())

    def _wait_for(self, run: int, step: int, packet_type: str) -> list[str]:
        try:
            return self._read()
        except TimeoutError as exc:
            # Step faults expose only the message. Preserve the original exception
            # for reset (step zero), where the caller can inspect its notes.
            if step:
                raise TimeoutError(f"{exc} (waiting_for={packet_type})") from exc
            exc.add_note(f"control={self.control} run={run} step={step} waiting_for={packet_type}")
            raise

    def _send(self, text: str) -> None:
        self._conn.settimeout(self._remaining())
        self._conn.sendall((text + "\n").encode("ascii"))

    def _frame(self, reply: list[str], seed: str) -> tuple[Frame, dict[str, int | str] | None]:
        if self._verifier is None:
            return decode_frame(reply, seed), None
        scope, payload = split_scope(reply)
        state = decode_frame(payload, seed)
        if scope["controller"] != self._controller or any(
            scope[key] != state[key] for key in ("seed", "tick", "character", "paused", "controls")
        ):
            raise ValueError("admission data and game frame disagree")
        return state, scope

    def _draw_frame(self, packet: list[str], seed: str, *, arriving: bool = False):
        """Bind optional public and private records to exactly one active draw."""
        self._draw = None
        header = extra = None
        observed = monotonic_ns()
        if packet[0] == "VIEW1":
            if not self._public_hud or len(packet) < 8:
                raise ValueError("unexpected VIEW1 record")
            extra, packet = packet[1:7], packet[7:]
        if arriving:
            if len(packet) < 5 or packet[0] != "ARRIVE" or packet[3] not in _DOORS:
                raise ValueError("missing room arrival")
            header, packet = packet[:4], packet[4:]
        state, scope = self._frame(packet, seed)
        if extra is not None:
            counts = decode_hud(extra[:5], state)
            audit = None
            if self._placement is not None:
                audit = decode_scene(extra[5], self._placement, state)
            elif extra[5] != "-":
                raise ValueError("unsolicited private scene data")
            self._draw = observed, counts, audit
        elif self._public_hud and not state["paused"]:
            raise ValueError("missing VIEW1 for active draw")
        return state, scope, header

    def _record(self, info: dict, image: NDArray[np.uint8] | None = None) -> None:
        if self._recorder is not None:
            self._recorder.append(info, image)

    def _identity(self) -> dict[str, str]:
        suffix = f":{self._part}" if self._part else ""
        return dict(instance=self.instance, segment=f"{self.instance}:{self._run}{suffix}")

    def _boundary(self, kind: str, reason: str, **details) -> None:
        event = dict(kind=kind, reason=reason, at_ns=monotonic_ns(), **self._identity(), **details)
        if self._state is not None:
            event.update(
                source_ready_ns=self._ready,
                source_tick=self._state["tick"],
                source_present=self._state["present"],
            )
        self._ended = True
        self._record(event)

    def _capture(self, state: Frame, info: dict) -> NDArray[np.uint8]:
        rgb = self._window.read_rgb(present=state["present"])
        ready = monotonic_ns()
        if self._draw is not None and not rgb.any():
            raise ValueError("blank game draw for active public observation")
        self._view = self._audit = None
        if self._draw is not None:
            observed, counts, self._audit = self._draw
            self._view = PublicView(
                self.instance,
                info.get("next_segment", info["segment"]),
                state["run"],
                state["step"],
                state["tick"],
                state["present"],
                observed,
                ready,
                *counts,
            )
            self._draw = None
        info.update(
            state=state.copy(),
            ready_ns=ready,
            identical_pixels=self._image is not None and np.array_equal(rgb, self._image),
        )
        self._record(info, None if state["paused"] else rgb)
        self._state, self._image, self._ready = state, rgb, ready
        return rgb.copy()

    def _first_draw(
        self,
        run: int,
        step: int,
        seed: str,
        *,
        arrival_tick: int | None = None,
        marker: list[str] | None = None,
    ):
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
        state, scope, header = self._draw_frame(packet, seed, arriving=arrival_tick is not None)
        stamp = state["run"], state["step"], state["tick"], state["present"]
        if stamp != (run, step, tick, present):
            raise ValueError("observation does not match its X11 draw barrier")
        return state, scope, header

    def _reset_request(
        self, seed: int | None, options: dict[str, object] | None
    ) -> tuple[str, str, Placement | None]:
        """Validate the public request before touching the current session."""
        if options is not None and type(options) is not dict:
            raise ValueError("reset options must be a dictionary or None")
        if self._scenario:
            if seed is not None and options is not None and len(options) == 1:
                placement = options.get("placement")
                if type(placement) is Placement:
                    requested, command = placement.prepared_reset(seed)
                    return requested, command, placement
            raise ValueError("prepared session requires a seed and a single placement")
        if options and not (
            self._comparison
            and options.keys() == {"comparison_items"}
            and options["comparison_items"] is True
        ):
            raise ValueError("no reset options; use a J835 numeric seed")
        requested = (
            game_seed(seed)
            if seed is not None
            else encode_seed(int(self.np_random.integers(1, 2**32)))
        )
        return requested, ("RESET_ITEMS " if options else "RESET ") + requested, None

    def _handshake(self) -> dict | None:
        hello = self._wait_for(1, 0, "READY")
        if self._verifier is not None:
            scope, hello = split_scope(hello)
            if hello != ["READY", "1", self.control]:
                raise ValueError("expected a fresh J835 admission handshake")
            cold_start = self._verifier.confirm(1, scope)
            self._controller = scope["controller"]
            self._run = 1
            return cold_start
        if len(hello) != 3 or hello[0] != "READY" or hello[2] != self.control:
            raise ValueError("unexpected game handshake")
        self._run = int(hello[1])
        if self._run <= 0:
            raise ValueError("invalid initial run")
        return None

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[NDArray[np.uint8], dict]:
        if self._closed:
            raise RuntimeError("start a fresh session")
        requested, command, placement = self._reset_request(seed, options)
        super().reset(seed=seed)
        try:
            self._window.release()
            self._window.check()
            if self._state is not None and not self._ended:
                self._boundary("close", "reset", terminated=False, truncated=True)
            self._deadline = monotonic() + self._timeout
            cold_start = self._handshake() if not self._run else None
            self._image = self._state = None
            self._placement = placement
            self._draw = self._view = self._audit = None
            self._send(command)
            state, scope, _ = self._first_draw(self._run + 1, 0, requested)
            if not clean_reset(state):
                raise ValueError("reset did not yield a clean new run")
            self._run, self._ended = state["run"], False
            self._part = 0
            info: dict[str, object] = dict(
                kind="reset", seed=requested, paused=False, **self._identity()
            )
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

    def observe(self) -> NDArray[np.uint8]:
        """Return a private copy of the last complete RGB frame."""
        if self._image is None:
            raise RuntimeError("no current observation")
        return self._image.copy()

    def observe_public(self) -> PublicView:
        """Read the current synchronized HUD; request public_hud=True at launch."""
        if self._ended or self._view is None:
            raise RuntimeError("no current public observation")
        return self._view

    def scene_evidence(self) -> dict:
        """Copy the private event record for a prepared draw, outside policy and teacher APIs."""
        if self._ended or self._audit is None:
            raise RuntimeError("no current scene evidence")
        return deepcopy(self._audit)

    def get_state(self) -> Frame:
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
        if len(reply) < 3 or reply[1] not in _DOORS:
            raise ValueError("unexpected transition trigger")
        leave = int(reply[1])
        edge, scope = self._frame(reply[2:], old["seed"])
        info.update(departure=edge, released_ns=monotonic_ns())
        if scope is not None:
            info["departure_scope"] = scope
        # LeaveDoor can still reflect the previous door on an ordinary descent.
        # Only accept suppressed direction queries if a real level change follows.
        check_departure(old, edge, info["selected"])
        self._send(f"NEUTRAL {edge['run']} {edge['step']}")
        marker = self._wait_for(edge["run"], edge["step"], "DRAW/END")
        if marker[0] == "END":
            return self._finish(old, marker, info)
        state, scope, arrival = self._first_draw(
            edge["run"], edge["step"], old["seed"], arrival_tick=edge["tick"] + 1, marker=marker
        )
        room_at, level_at, enter = map(int, arrival[1:])
        if arrival[1:3] != [str(room_at), str(level_at)]:
            raise ValueError("invalid room event counters")
        kind = check_arrival(edge, state, room_at, level_at or None, leave, enter)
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

    def step(self, action: int | np.integer) -> tuple[NDArray[np.uint8], float, bool, bool, dict]:
        old = self._state
        if old is None or self._ended:
            raise RuntimeError("reset required")
        mask = validate_mask(action, self.allowed)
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
            state, _, _ = self._draw_frame(reply, old["seed"])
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
            paired, valid = check_step(old, state, mask)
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

    def takeover(self) -> None:
        """Stop dispatch and end this session before handing over control."""
        if not self._closed:
            try:
                self._window.release()
                self._boundary("fault", "takeover", terminated=False, truncated=True)
            finally:
                self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._window.close()
            if self._state is not None and not self._ended:
                self._boundary("close", "closed", terminated=False, truncated=True)
        finally:
            self._state = self._image = None
            self._draw = self._audit = self._view = self._placement = None
            self._conn.close()

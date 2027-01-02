"""Spawn-safe, bounded latest-value mailboxes for the local dashboard."""

import fcntl
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.reduction import DupFd
from socket import MSG_PEEK, socket

import numpy as np

from ._protocol import FINISH_STATUS, STATE_LIMIT, choice, encode, frame_meta, integer, state_bytes

FRAME_HEIGHT = 480
FRAME_WIDTH = 854
FRAME_SHAPE = (FRAME_HEIGHT, FRAME_WIDTH, 3)
FRAME_BYTES = math.prod(FRAME_SHAPE)

_FRAMES, _FRAME_BYTES, _FRAME_NS, _DROPPED, _CONTENDED = range(5)
ENCODED, SERVED, STALE, CLIENTS, ENCODE_NS, SEND_NS, BYTES = range(7)


class _Gate:
    def __init__(self, descriptor: int):
        self._file = os.fdopen(descriptor, "rb", buffering=0)

    def __reduce__(self):
        return _restore_gate, (DupFd(self._file.fileno()),)

    @contextmanager
    def try_lock(self):
        # Each attempt gets its own open description. A killed owner releases its lock.
        descriptor = os.open(f"/proc/self/fd/{self._file.fileno()}", os.O_RDONLY | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True
        finally:
            os.close(descriptor)


def _restore_gate(handle) -> _Gate:
    return _Gate(handle.detach())


class _Records:
    def __init__(self, context, capacity: int, name: str):
        self.gate = _Gate(os.memfd_create(name, os.MFD_CLOEXEC))
        self._capacity = capacity
        self._data = context.RawArray("B", 2 * capacity)
        self._size = context.RawArray("I", 2)
        self._active = context.RawValue("B", 0)

    def read_locked(self) -> bytes:
        bank = self._active.value
        offset = bank * self._capacity
        return bytes(memoryview(self._data).cast("B")[offset : offset + self._size[bank]])

    def write_locked(self, data: bytes) -> None:
        size = len(data)
        if size > self._capacity:
            raise ValueError("dashboard mailbox limit exceeded")
        bank = 1 - self._active.value
        offset = bank * self._capacity
        memoryview(self._data).cast("B")[offset : offset + size] = data
        self._size[bank] = size
        # The other bank remains readable if the publisher dies before committing.
        self._active.value = bank


@dataclass(frozen=True, slots=True)
class _Record:
    generation: int = 0
    serial: int = 0
    meta: dict | None = None
    terminal: str | None = None
    valid: bool = False


class _Lane:
    def __init__(self, context):
        self.records = _Records(context, 512, "isaacvision-preview-frame")
        self.pixels = context.RawArray("B", FRAME_BYTES)
        self.valid = context.RawValue("B", 0)
        self.encoded_serial = context.RawValue("Q", 0)
        self.counts = context.RawArray("Q", 5)

    def record_locked(self) -> _Record:
        payload = self.records.read_locked()
        if not payload:
            return _Record()
        generation, serial, meta, terminal = json.loads(payload)
        return _Record(generation, serial, meta, terminal, bool(self.valid.value))

    def read(self, *, with_pixels: bool = False) -> tuple[_Record, bytes | None] | None:
        with self.records.gate.try_lock() as locked:
            if not locked:
                return None
            record = self.record_locked()
            pixels = bytes(self.pixels) if record.valid and with_pixels else None
            return record, pixels

    def drop_replaced_locked(self, previous: _Record) -> None:
        if previous.valid and self.encoded_serial.value != previous.serial:
            self.counts[_DROPPED] += 1


class _Shared:
    def __init__(self, context, producers: int):
        self.lanes = tuple(_Lane(context) for _ in range(producers + 1))
        self.state = _Records(context, STATE_LIMIT - 1, "isaacvision-preview-state")
        self.state_heartbeat = context.RawValue("Q", 0)
        self.service = context.RawArray("Q", 7)

    def stats(self, *, online: bool) -> dict:
        counts = [tuple(lane.counts) for lane in self.lanes]
        encoded, served, stale, clients, encode_ns, send_ns, sent_bytes = self.service
        return {
            "frames": sum(row[_FRAMES] for row in counts),
            "encoded": encoded,
            "served": served,
            "dropped": sum(row[_DROPPED] + row[_CONTENDED] for row in counts),
            "stale": stale,
            "clients": clients if online else 0,
            "encode_ms": encode_ns / 1e6,
            "send_ms": send_ns / 1e6,
            "bytes": sent_bytes,
            "frame_bytes": sum(row[_FRAME_BYTES] for row in counts),
            "frame_ms": sum(row[_FRAME_NS] for row in counts) / 1e6,
        }

    def update(self, value) -> bool:
        payload, heartbeat = state_bytes(value, now_ns=time.monotonic_ns())
        with self.state.gate.try_lock() as locked:
            if not locked or (heartbeat is not None and heartbeat < self.state_heartbeat.value):
                return False
            self.state.write_locked(payload)
            if heartbeat is not None:
                self.state_heartbeat.value = heartbeat
        return True

    def read_state(self) -> bytes | None:
        with self.state.gate.try_lock() as locked:
            return self.state.read_locked() if locked else None


def _ordered(previous: _Record, meta: dict) -> bool:
    generation = meta["generation"]
    if generation < previous.generation or (
        generation == previous.generation and previous.terminal
    ):
        return False
    old = previous.meta
    if old is None:
        return True
    same_instance = meta["instance"] == old["instance"]
    if meta["ready_ns"] <= old["ready_ns"] or (same_instance and meta["present"] <= old["present"]):
        return False
    if generation > previous.generation:
        return not same_instance or meta["segment"] > old["segment"]
    return (
        same_instance
        and meta["step"] > old["step"]
        and all(meta[field] == old[field] for field in ("segment", "scene", "goal", "snapshot"))
    )


class FrameBus:
    """Publish verified native RGB into a run's bounded preview lanes.

    Notes:
        Pass this bus only to trusted local publishers as a spawn argument.
        Publishing does not verify game pixels; the caller must establish
        the frame's in-game provenance before submitting it. The producer
        keeps the same generation, segment, scene, goal, and snapshot
        throughout an attempt. Step and present strictly advance; a new
        generation on the same instance also advances the native segment.
        Calls never wait for a reader or another writer; retry a contended
        terminal publication if required, before reusing a lane.

    Attributes:
        There are no public data attributes. This object is bound to the
        Dashboard and its producer/model lane count for one context.
    """

    def __init__(self, lanes: tuple[_Lane, ...], life: socket, stale_ns: int):
        self._lanes = lanes
        self._life = life
        self._stale_ns = stale_ns

    def _online(self) -> bool:
        try:
            return bool(self._life.recv(1, MSG_PEEK))
        except BlockingIOError:
            return True
        except OSError:
            return False

    def frame(self, index: int, meta: dict, rgb: np.ndarray) -> bool:
        """Try to replace the lane's latest frame; return False on an operational drop."""
        lanes = self._lanes
        if not lanes or not self._online():
            return False
        started = time.monotonic_ns()
        lane = lanes[integer(index, "index", 0, len(lanes) - 1)]
        meta = frame_meta(meta, model=index == len(lanes) - 1, now_ns=started)
        if type(rgb) is not np.ndarray or rgb.shape != FRAME_SHAPE or rgb.dtype != np.uint8:
            raise ValueError("dashboard frame must be native uint8 RGB")
        with lane.records.gate.try_lock() as locked:
            if not locked:
                # Contention telemetry is best effort across simultaneous publishers.
                lane.counts[_CONTENDED] += 1
                return False
            previous = lane.record_locked()
            if started - meta["ready_ns"] >= self._stale_ns or not _ordered(previous, meta):
                lane.counts[_DROPPED] += 1
                return False
            serial = previous.serial + 1
            payload = encode((meta["generation"], serial, meta, None))
            lane.drop_replaced_locked(previous)
            # A publisher killed during a raw write must not expose mismatched pixels.
            lane.valid.value = 0
            np.copyto(np.frombuffer(lane.pixels, dtype=np.uint8).reshape(FRAME_SHAPE), rgb)
            lane.records.write_locked(payload)
            lane.valid.value = 1
            lane.counts[_FRAMES] += 1
            lane.counts[_FRAME_BYTES] += FRAME_BYTES
            lane.counts[_FRAME_NS] += time.monotonic_ns() - started
        return True

    def finish(self, index: int, generation: int, status: str) -> bool:
        """Try to retire a generation without allowing late frames to reopen it."""
        lanes = self._lanes
        if not lanes or not self._online():
            return False
        lane = lanes[integer(index, "index", 0, len(lanes) - 1)]
        integer(generation, "generation", 1)
        choice(status, "finish status", FINISH_STATUS)
        with lane.records.gate.try_lock() as locked:
            if not locked:
                return False
            previous = lane.record_locked()
            if generation <= previous.generation and previous.terminal is not None:
                return generation == previous.generation and status == previous.terminal
            if generation < previous.generation:
                return False
            payload = encode((generation, previous.serial, previous.meta, status))
            lane.drop_replaced_locked(previous)
            lane.valid.value = 0
            lane.records.write_locked(payload)
        return True

"""Bounded Linux shared-memory transport for verified RGB segments."""

from __future__ import annotations

import fcntl
import hashlib
import math
import mmap
import multiprocessing as mp
import os
import random
import re
import threading
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from itertools import islice, pairwise
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from time import monotonic, sleep
from types import TracebackType
from typing import Literal, Never, TypedDict
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

_SHM = Path("/dev/shm")
_SHAPE = (480, 854, 3)
_FRAME_BYTES = math.prod(_SHAPE)
_MAX_CAPACITY = 4096
_MAX_SEGMENT = 97
_KEY = re.compile(r"[A-Za-z0-9._-]{1,128}")
_POOL_ID = re.compile(r"[0-9a-f]{32}")
_SEALED = 128
_DISCARDED = 255
_RECORD_BYTES = 17


@dataclass(frozen=True, slots=True)
class Ticket:
    """Identify one whole-segment reservation in a frame pool.

    Notes:
        Tickets are immutable, spawn-safe, pool-local, and expire at reclamation.
        A slot position alone is never sufficient to address a frame.
        Serialized tickets are checked when received from another process.

    Attributes:
        owner: Nonnegative producer instance number.
        key: Opaque ASCII trial key of 1–128 letters, digits, dots, underscores or hyphens.
        generation: Positive, increasing reservation number within the pool.
        slots: Ordered slot numbers for the full reservation, including its last frame.
    """

    owner: int
    key: str
    generation: int
    slots: tuple[int, ...]
    _pool_id: str = field(repr=False)

    def __setstate__(self, state: object) -> None:
        if type(state) is not list or len(state) != 5:
            raise ValueError("invalid ticket state")
        owner, key, generation, slots, pool_id = state
        if type(owner) is not int or owner < 0:
            raise ValueError("invalid ticket owner")
        if type(key) is not str or _KEY.fullmatch(key) is None:
            raise ValueError("invalid trial key")
        if type(generation) is not int or generation < 1:
            raise ValueError("invalid ticket generation")
        if (
            type(slots) is not tuple
            or not 1 <= len(slots) <= _MAX_SEGMENT
            or any(type(slot) is not int or not 0 <= slot < _MAX_CAPACITY for slot in slots)
            or len(set(slots)) != len(slots)
        ):
            raise ValueError("invalid ticket slots")
        if type(pool_id) is not str or _POOL_ID.fullmatch(pool_id) is None:
            raise ValueError("invalid ticket pool identity")
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "_pool_id", pool_id)


def _ticket_digest(ticket: Ticket) -> bytes:
    # Hex integer fields avoid imposing a machine-word limit on producer IDs.
    slots = ",".join(str(slot) for slot in ticket.slots)
    identity = f"{ticket._pool_id}:{ticket.owner:x}:{ticket.key}:{ticket.generation:x}:{slots}"
    return hashlib.blake2b(identity.encode("ascii"), digest_size=16).digest()


@contextmanager
def _open_fd(path: Path, flags: int) -> Generator[int]:
    fd = os.open(path, flags, 0o600)
    try:
        yield fd
    finally:
        os.close(fd)


@dataclass(frozen=True, slots=True)
class FrameWriter:
    """Spawn-safe write endpoint for trusted producer processes.

    Notes:
        The producer admits its own ticket at job receipt. Each write then checks
        the full ticket against the active shared reservation under its lock.
        This endpoint cannot publish or lease frames.

    Attributes:
        timeout: Positive upper bound on waiting for a ticket lock, in seconds.
    """

    timeout: float
    _pool_id: str = field(repr=False)
    _pixels: Path = field(repr=False)

    def _record_path(self, ticket: Ticket) -> Path:
        return _SHM / f"iv-ticket-{self._pool_id}-{ticket.generation:x}"

    @contextmanager
    def _record(self, ticket: Ticket, *, discarding: bool = False) -> Generator[tuple[int, int]]:
        path = self._record_path(ticket)
        with ExitStack() as opened:
            try:
                fd = opened.enter_context(_open_fd(path, os.O_RDWR))
            except FileNotFoundError as exc:
                raise ValueError("ticket has no active write reservation") from exc
            # The kernel releases flock even if a producer dies during the copy.
            # Independent descriptors lock separate tickets without blocking readers.
            deadline = monotonic() + self.timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out acquiring the ticket lock") from exc
                    sleep(min(remaining, 0.01))
            record = os.read(fd, _RECORD_BYTES + 1)
            if len(record) != _RECORD_BYTES or record[1:] != _ticket_digest(ticket):
                raise ValueError("ticket does not match an active write reservation")
            progress = record[0]
            frames = len(ticket.slots)
            # Discard replaces progress after the producer has returned or exited.
            if not discarding and not (
                progress <= frames or _SEALED < progress <= _SEALED + frames
            ):
                raise ValueError("invalid progress in ticket record")
            yield fd, progress

    def put(self, ticket: Ticket, offset: int, rgb: NDArray[np.uint8]) -> None:
        """Copy one native-size RGB frame into the next slot of the reservation."""
        with self._record(ticket) as (record, progress):
            if progress >= len(ticket.slots) or offset != progress:
                raise RuntimeError("frame is out of order or the ticket is full or sealed")
            byte_offset = ticket.slots[offset] * _FRAME_BYTES
            page, within_page = divmod(byte_offset, mmap.ALLOCATIONGRANULARITY)
            with (
                _open_fd(self._pixels, os.O_RDWR) as pixels,
                mmap.mmap(
                    pixels,
                    within_page + _FRAME_BYTES,
                    access=mmap.ACCESS_WRITE,
                    offset=page * mmap.ALLOCATIONGRANULARITY,
                ) as mapping,
            ):
                destination = np.ndarray(_SHAPE, dtype=np.uint8, buffer=mapping, offset=within_page)
                np.copyto(destination, rgb, casting="no")
                del destination
            _set_progress(record, progress + 1)

    def seal(self, ticket: Ticket, count: int) -> None:
        """End writing and record the exact populated length, including the last frame."""
        with self._record(ticket) as (record, progress):
            if not 0 < progress < _SEALED or progress != count:
                raise RuntimeError("seal must match the written length of an unsealed ticket")
            _set_progress(record, _SEALED + progress)


def _set_progress(fd: int, progress: int) -> None:
    if os.pwrite(fd, bytes([progress]), 0) != 1:
        raise OSError("could not update ticket progress")


@dataclass(slots=True)
class _Segment:
    ticket: Ticket
    count: int
    record: SharedMemory | None
    state: Literal["reserved", "checking", "published", "failed", "retired", "discarding"] = (
        "reserved"
    )
    readers: int = 0

    def unlink_record(self) -> None:
        if self.record is not None:
            self.record.unlink()
            self.record = None


def _view(mapping: mmap.mmap, slot: int) -> NDArray[np.uint8]:
    return np.frombuffer(
        mapping, dtype=np.uint8, count=_FRAME_BYTES, offset=slot * _FRAME_BYTES
    ).reshape(_SHAPE)


class FramePool:
    """Own a bounded shared RGB pool and authorize segments for sampling.

    Notes:
        Use the pool as a single-use context manager in the supervising process.
        Pass only its writer and tickets to spawned producers, which the caller
        supervises and joins. Read leases are zero-copy, read-only and valid only
        in their context; copy into independent batch storage before asynchronous
        use. Discard requires that the producer has returned its reservation or
        exited. Closing stops new operations, waits up to timeout for local leases
        and verification, and unlinks the pool.

    Attributes:
        capacity: Number of full-resolution RGB frame slots, from 1 to 4096.
        timeout: Positive wait bound in seconds, up to threading.TIMEOUT_MAX.
        writer: Write-only endpoint, available while the pool is open.
    """

    def __init__(self, capacity: int, *, timeout: float) -> None:
        self._capacity = capacity
        self._timeout = timeout
        self._guard = threading.Condition()
        self._mapping: mmap.mmap | None = None
        self._closing = False
        self._free = set(range(capacity))
        self._segments: dict[int, _Segment] = {}
        self._keys: set[str] = set()
        self._cursor = 0
        self._generation = 0
        self._high_water = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def writer(self) -> FrameWriter:
        with self._guard:
            self._require_open()
            return self._writer

    def __enter__(self) -> FramePool:
        if self._mapping is not None or self._closing:
            raise RuntimeError("frame pool contexts are single-use")
        size = self.capacity * _FRAME_BYTES
        pool_id = uuid4().hex
        with ExitStack() as resources:
            memory = SharedMemory(name=f"iv-rgb-{pool_id}", create=True, size=size)
            resources.callback(memory.close)
            resources.callback(memory.unlink)
            pixels = _SHM / memory.name
            writer = FrameWriter(self.timeout, pool_id, pixels)
            with _open_fd(pixels, os.O_RDWR) as fd:
                # Reject insufficient tmpfs space at startup, before a writer can SIGBUS.
                os.posix_fallocate(fd, 0, size)
                mapping = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
            self._writer = writer
            self._resources = resources.pop_all()
            self._mapping = mapping
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        with self._guard:
            self._closing = True
            drained = self._guard.wait_for(
                lambda: (
                    not any(
                        segment.readers or segment.state in {"checking", "discarding"}
                        for segment in self._segments.values()
                    )
                ),
                timeout=self.timeout,
            )
            for segment in self._segments.values():
                self._resources.callback(segment.unlink_record)
            self._segments.clear()
            self._keys.clear()
            self._free = set(range(self.capacity))
            # NumPy views retain the read-only mapping if references escape a lease.
            # Unlinking still isolates those pages from every future reservation.
            self._mapping = None
        self._resources.close()
        if not drained:
            message = "timed out draining frame pool leases or verification"
            if exc is None:
                raise TimeoutError(message)
            exc.add_note(message)

    def _require_open(self) -> mmap.mmap:
        mapping = self._mapping
        if mapping is None or self._closing:
            raise RuntimeError("frame pool is not open")
        return mapping

    def _segment(self, ticket: Ticket) -> tuple[_Segment, mmap.mmap]:
        mapping = self._require_open()
        if ticket._pool_id != self._writer._pool_id:
            raise ValueError("ticket belongs to another pool")
        segment = self._segments.get(ticket.generation)
        if segment is None or segment.ticket != ticket:
            raise ValueError("ticket is stale or does not match its reservation")
        return segment, mapping

    def _release(self, segment: _Segment) -> None:
        ticket = segment.ticket
        self._free.update(ticket.slots[: segment.count])
        del self._segments[ticket.generation]
        self._keys.remove(ticket.key)

    def reserve(self, owner: int, key: str, frames: int) -> Ticket | None:
        """Reserve a positive number of frames in one segment, or return None if full."""
        with self._guard:
            self._require_open()
            if key in self._keys:
                raise ValueError("trial key is already active")
            if frames > len(self._free):
                return None
            ring = ((self._cursor + distance) % self.capacity for distance in range(self.capacity))
            slots = tuple(islice((slot for slot in ring if slot in self._free), frames))
            next_cursor = (slots[-1] + 1) % self.capacity
            generation = self._generation + 1
            ticket = Ticket(owner, key, generation, slots, self._writer._pool_id)
            path = self._writer._record_path(ticket)
            # Only the supervisor registers these objects with the resource tracker.
            # Workers open raw descriptors, so closing one cannot unlink another's work.
            record = SharedMemory(name=path.name, create=True, size=_RECORD_BYTES)
            try:
                with _open_fd(path, os.O_WRONLY) as fd:
                    if os.write(fd, b"\0" + _ticket_digest(ticket)) != _RECORD_BYTES:
                        raise OSError("could not initialize ticket record")
            except BaseException:
                record.unlink()
                raise
            finally:
                record.close()
            self._generation = generation
            self._cursor = next_cursor
            self._segments[generation] = _Segment(ticket, frames, record)
            self._keys.add(key)
            self._free.difference_update(slots)
            self._high_water = max(self._high_water, self.capacity - len(self._free))
            return ticket

    def publish(self, ticket: Ticket, hashes: Sequence[str]) -> None:
        """Publish a verified segment requiring no separate approval."""
        with self.publication(ticket, hashes):
            pass

    @contextmanager
    def publication(self, ticket: Ticket, hashes: Sequence[str]) -> Generator[None]:
        """Enter after checking every sealed frame. Publish only on successful exit.

        A mismatch, lock timeout or failed approval isolates the reservation
        until discard. Readers cannot borrow the segment during approval.
        """
        expected = tuple(hashes)
        with self._guard:
            segment, mapping = self._segment(ticket)
            if segment.state != "reserved":
                raise RuntimeError("ticket is not awaiting publication")
            segment.state = "checking"

        fallback: Literal["failed", "reserved"] = "failed"
        try:
            with self._writer._record(ticket) as (_, progress):
                if progress < _SEALED:
                    fallback = "reserved"
                    raise RuntimeError("cannot publish an unsealed ticket")
                count = progress - _SEALED
            if len(expected) != count or any(
                hashlib.blake2b(_view(mapping, slot), digest_size=16).hexdigest() != digest
                for slot, digest in zip(ticket.slots[:count], expected, strict=False)
            ):
                raise ValueError("sealed frame hashes do not match")
            yield
            with self._guard:
                self._require_open()
                segment.unlink_record()
                self._free.update(ticket.slots[count:])
                segment.count = count
                segment.state = "published"
        finally:
            with self._guard:
                if segment.state == "checking":
                    segment.state = fallback
                self._guard.notify_all()

    @contextmanager
    def read(
        self, ticket: Ticket, start: int, stop: int, *, decisions: int | None = None
    ) -> Generator[tuple[NDArray[np.uint8], ...]]:
        """Lease a span; decision readers must identify and exclude the actual last draw."""
        with self._guard:
            segment, mapping = self._segment(ticket)
            if segment.state != "published":
                raise RuntimeError("ticket is not published for sampling")
            if stop > segment.count:
                raise ValueError("window extends beyond the published segment")
            if decisions is not None and (segment.count != decisions + 1 or stop > decisions):
                raise ValueError("decision count disagrees with the sealed terminal draw")
            published = ticket.slots[: segment.count]
            frames = tuple(_view(mapping, slot) for slot in published[start:stop])
            segment.readers += 1
        try:
            yield frames
        finally:
            with self._guard:
                segment.readers -= 1
                if segment.state == "retired" and not segment.readers and not self._closing:
                    self._release(segment)
                self._guard.notify_all()

    def retire(self, ticket: Ticket) -> None:
        """Stop sampling and reclaim the published slots once all readers have left."""
        with self._guard:
            segment, _ = self._segment(ticket)
            if segment.state != "published":
                raise RuntimeError("only a published ticket may be retired")
            segment.state = "retired"
            if not segment.readers:
                self._release(segment)

    def discard(self, ticket: Ticket) -> None:
        """Reclaim an unpublished ticket after its writer has returned or exited."""
        with self._guard:
            segment, _ = self._segment(ticket)
            if segment.state not in {"reserved", "failed"}:
                raise RuntimeError("only an inactive, unpublished write may be discarded")
            segment.state = "discarding"
        try:
            with self._writer._record(ticket, discarding=True) as (record, _):
                _set_progress(record, _DISCARDED)
            with self._guard:
                if not self._closing:
                    segment.unlink_record()
                    self._release(segment)
        finally:
            with self._guard:
                segment.state = "failed"
                self._guard.notify_all()

    def stats(self) -> dict[str, int]:
        """Return frame and lease counts, without trial keys or producer identities."""
        with self._guard:
            result = {
                "capacity": self.capacity,
                "free": len(self._free),
                "readers": 0,
                "reserved": 0,
                "published": 0,
                "retired": 0,
                "high_water": self._high_water,
            }
            for segment in self._segments.values():
                group = segment.state if segment.state in {"published", "retired"} else "reserved"
                result[group] += segment.count
                result["readers"] += segment.readers
            return result


def _pattern(seed: int, offset: int) -> NDArray[np.uint8]:
    frame = np.full(_SHAPE, (seed * 23 + offset * 31) % 256, dtype=np.uint8)
    frame[0, 0] = (seed, offset, 255)
    frame[-1, -1] = (offset, 255, seed)
    return frame


def _pattern_hashes(seed: int, count: int) -> list[str]:
    return [
        hashlib.blake2b(_pattern(seed, offset), digest_size=16).hexdigest()
        for offset in range(count)
    ]


def _exercise_write(writer: FrameWriter, ticket: Ticket, seed: int, crash: bool) -> None:
    writer.put(ticket, 0, _pattern(seed, 0))
    with ExitStack() as injection:
        if crash:
            from unittest.mock import patch

            # Interrupt after touching pixels but before advancing progress or releasing flock.
            copy = np.copyto

            def interrupted_copy(
                dst: NDArray[np.uint8], src: NDArray[np.uint8], *, casting: Literal["no"]
            ) -> Never:
                copy(dst[:1], src[:1], casting=casting)
                os._exit(19)

            injection.enter_context(patch.object(np, "copyto", interrupted_copy))
        for offset in (1, 2):
            writer.put(ticket, offset, _pattern(seed, offset))
    writer.seal(ticket, 3)


def _spawn_write(writer: FrameWriter, ticket: Ticket, seed: int, crash: bool) -> int:
    process = mp.get_context("spawn").Process(
        target=_exercise_write, args=(writer, ticket, seed, crash)
    )
    process.start()
    try:
        process.join(writer.timeout)
        if process.exitcode is None:
            raise TimeoutError("frame pool self-check writer did not finish")
        return process.exitcode
    finally:
        if process.is_alive():
            process.kill()
            process.join(writer.timeout)
            if process.exitcode is None:
                raise TimeoutError("frame pool self-check could not reap the killed writer")
        process.close()


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"frame pool self-check: {message}")


def _exercise_reserve(pool: FramePool, owner: int, key: str, frames: int, message: str) -> Ticket:
    ticket = pool.reserve(owner, key, frames)
    if ticket is None:
        raise RuntimeError(f"frame pool self-check: {message}")
    return ticket


@contextmanager
def _reject(error: type[Exception]) -> Generator[None]:
    try:
        yield
    except error:
        return
    raise RuntimeError(f"frame pool self-check: expected {error.__name__}")


def _check_window(pool: FramePool, ticket: Ticket, seed: int, start: int, stop: int) -> None:
    with pool.read(ticket, start, stop) as frames:
        _check(len(frames) == stop - start, "window length")
        for offset, frame in enumerate(frames, start):
            _check(not frame.flags.writeable, "writable reader view")
            _check(np.array_equal(frame, _pattern(seed, offset)), "window pixel mismatch")


def _exercise_readers(pool: FramePool, ticket: Ticket) -> None:
    ready = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]

    def read(index: int) -> None:
        with pool.read(ticket, index, index + 2) as frames:
            ready[index].set()
            _check(release[index].wait(pool.timeout), "reader did not receive its release signal")
            for offset, frame in enumerate(frames, index):
                _check(np.array_equal(frame, _pattern(0, offset)), "overwrote borrowed frame")

    with ThreadPoolExecutor(max_workers=2) as workers:
        readers = [workers.submit(read, index) for index in range(2)]
        try:
            _check(all(signal.wait(pool.timeout) for signal in ready), "readers did not acquire")
            _check(pool.stats()["readers"] == 2, "concurrent reader count")
            pool.retire(ticket)
            with _reject(RuntimeError), pool.read(ticket, 0, 1):
                pass
            release[1].set()
            readers[1].result(pool.timeout)
            _check(pool.stats()["readers"] == 1, "one early reader exit invalidated the other")
            _check(pool.reserve(2, "too-large", 6) is None, "reused frames still held by a reader")
        finally:
            for signal in release:
                signal.set()
        readers[0].result(pool.timeout)
    _check(pool.stats()["free"] == 8, "last reader did not reclaim the segment")


class _PoolExercise(TypedDict):
    stats: dict[str, int]
    ring_wraps: int
    slot_orders: list[list[int]]
    generations: list[int]
    published_frames: int
    windows: int
    concurrent_readers: int
    interrupted_exitcode: int
    interrupted_generation: int
    recovered_generation: int
    recovered_slots: list[int]
    resources_released: bool


def exercise_pool(*, timeout: float) -> _PoolExercise:
    """Exercise ring reuse, rejection, process death and lease cleanup on eight synthetic slots."""
    rng = random.Random(0)
    slot_orders = []
    generations = []
    wraps = 0
    windows = 0
    written = 0
    with FramePool(8, timeout=timeout) as pool:
        writer = pool.writer
        first = None
        for seed in range(6):
            ticket = _exercise_reserve(pool, 0, "reused", 5, "reservation leaked")
            if first is None:
                first = ticket
                with _reject(ValueError):
                    writer.put(replace(ticket, owner=1), 0, _pattern(seed, 0))
                with _reject(RuntimeError):
                    writer.put(ticket, 1, _pattern(seed, 1))
                with _reject(RuntimeError), pool.read(ticket, 0, 1):
                    pass
                _check(_spawn_write(writer, ticket, seed, False) == 0, "spawned writer failed")
            else:
                with _reject(ValueError):
                    writer.put(first, 0, _pattern(seed, 0))
                with _reject(ValueError), pool.read(first, 0, 1):
                    pass
                _exercise_write(writer, ticket, seed, False)
            with _reject(RuntimeError):
                writer.put(ticket, 3, _pattern(seed, 3))
            pool.publish(ticket, _pattern_hashes(seed, 3))
            _check(pool.stats()["free"] == 5, "unused reserved frames were not returned")
            slot_orders.append(list(ticket.slots))
            generations.append(ticket.generation)
            wraps += sum(left > right for left, right in pairwise(ticket.slots))
            written += 3
            for _ in range(3):
                start = rng.randrange(3)
                _check_window(pool, ticket, seed, start, rng.randrange(start + 1, 4))
                windows += 1
            _check_window(pool, ticket, seed, 2, 3)
            windows += 1
            if seed == 0:
                _exercise_readers(pool, ticket)
            else:
                pool.retire(ticket)

        interrupted = _exercise_reserve(
            pool, 1, "interrupted", 8, "could not reserve interrupted segment"
        )
        exitcode = _spawn_write(writer, interrupted, 6, True)
        _check(exitcode == 19, "producer did not exit during its write")
        with _reject(RuntimeError):
            pool.publish(interrupted, _pattern_hashes(6, 1))
        with _reject(RuntimeError), pool.read(interrupted, 0, 1):
            pass
        pool.discard(interrupted)
        recovered = _exercise_reserve(
            pool, 1, "interrupted", 8, "interrupted segment did not release all slots"
        )
        _check(set(recovered.slots) == set(interrupted.slots), "recovery did not reuse slots")
        with _reject(ValueError):
            writer.put(interrupted, 1, _pattern(6, 1))
        _exercise_write(writer, recovered, 7, False)
        pool.publish(recovered, _pattern_hashes(7, 3))
        _check_window(pool, recovered, 7, 0, 3)
        written += 3
        windows += 1
        pool.retire(recovered)
        stats = pool.stats()
        leftover = _exercise_reserve(
            pool, 2, "unpublished-at-close", 1, "exit cleanup reservation failed"
        )

    _check(wraps >= 2, "fewer than two ring wraps")
    _check(generations == list(range(1, 7)), "generation sequence did not increase")
    _check(recovered.generation > interrupted.generation, "recovery reused the old generation")
    _check(stats["free"] == 8 and stats["readers"] == 0, "retained slots or leases")
    _check(
        not writer._pixels.exists() and not writer._record_path(leftover).exists(),
        "leaked shared resources",
    )
    return {
        "stats": stats,
        "ring_wraps": wraps,
        "slot_orders": slot_orders,
        "generations": generations,
        "published_frames": written,
        "windows": windows,
        "concurrent_readers": 2,
        "interrupted_exitcode": exitcode,
        "interrupted_generation": interrupted.generation,
        "recovered_generation": recovered.generation,
        "recovered_slots": list(recovered.slots),
        "resources_released": True,
    }

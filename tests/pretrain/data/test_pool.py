"""Offline tests for the shared RGB pool's Linux process and lease boundaries."""

import hashlib
import json
import multiprocessing as mp
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from isaacvision.pretrain.data import pool as pool_module
from isaacvision.pretrain.data.pool import FramePool, exercise_pool

_SHAPE = (480, 854, 3)
_WAIT = 10


def _rgb(value):
    frame = np.full(_SHAPE, value, dtype=np.uint8)
    frame[-1, -1] = (2, value, 3)
    return frame


def _hash(frame):
    return hashlib.blake2b(frame, digest_size=16).hexdigest()


def _put_and_seal(pool, ticket, *frames):
    for offset, frame in enumerate(frames):
        pool.writer.put(ticket, offset, frame)
    pool.writer.seal(ticket, len(frames))


def _wait_inside_copy(writer, ticket, started, release):
    original_copy = np.copyto

    def blocked_copy(destination, source, *, casting):
        original_copy(destination[:1], source[:1], casting=casting)
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("test writer was not released")
        original_copy(destination, source, casting=casting)

    np.copyto = blocked_copy
    writer.put(ticket, 0, _rgb(7))
    writer.seal(ticket, 1)


def test_acceptance_exercise():
    evidence = exercise_pool(timeout=_WAIT)
    json.dumps(evidence)
    assert evidence["ring_wraps"] >= 2
    assert evidence["slot_orders"][:2] == [[0, 1, 2, 3, 4], [5, 6, 7, 0, 1]]
    assert evidence["generations"] == [1, 2, 3, 4, 5, 6]
    assert evidence["published_frames"] == 21
    assert evidence["windows"] == 25
    assert evidence["concurrent_readers"] == 2
    assert evidence["interrupted_exitcode"] == 19
    assert evidence["recovered_generation"] > evidence["interrupted_generation"]
    assert sorted(evidence["recovered_slots"]) == list(range(8))
    assert evidence["resources_released"]
    assert evidence["stats"] == {
        "capacity": 8,
        "free": 8,
        "readers": 0,
        "reserved": 0,
        "published": 0,
        "retired": 0,
        "high_water": 8,
    }


def test_rejects_unsealed_and_bad_terminal_hash_then_reuses_reservation():
    opening, final = _rgb(10), _rgb(20)
    with FramePool(3, timeout=_WAIT) as pool:
        ticket = pool.reserve(0, "trial", 3)
        pool.writer.put(ticket, 0, opening)
        with pytest.raises(RuntimeError, match="unsealed"):
            pool.publish(ticket, [_hash(opening)])
        with pytest.raises(RuntimeError, match="written length"):
            pool.writer.seal(ticket, 2)
        pool.writer.put(ticket, 1, final)
        pool.writer.seal(ticket, 2)
        with pytest.raises(ValueError, match="hashes do not match"):
            pool.publish(ticket, [_hash(opening), _hash(opening)])
        with pytest.raises(RuntimeError, match="not awaiting"):
            pool.publish(ticket, [_hash(opening), _hash(final)])
        with pytest.raises(RuntimeError, match="not published"):
            with pool.read(ticket, 1, 2):
                pytest.fail("unverified terminal frame was exposed")
        assert pool.stats()["reserved"] == 3
        pool.discard(ticket)

        replacement = pool.reserve(0, "trial", 3)
        _put_and_seal(pool, replacement, opening, final[:, ::-1])
        pool.publish(replacement, [_hash(opening), _hash(np.ascontiguousarray(final[:, ::-1]))])
        assert pool.stats()["free"] == 1
        assert pool.stats()["published"] == 2
        with pool.read(replacement, 0, 2) as first, pool.read(replacement, 1, 2) as overlap:
            assert np.shares_memory(first[1], overlap[0])
            assert np.array_equal(first[1], final[:, ::-1])
            with pytest.raises(ValueError):
                first[1].setflags(write=True)
            with pytest.raises(ValueError):
                first[1][0, 0] = 0
        with pytest.raises(ValueError, match="beyond the published segment"):
            with pool.read(replacement, 1, 3):
                pytest.fail("read included unused reservation slots")
        with pytest.raises(RuntimeError):
            pool.discard(replacement)
        pool.retire(replacement)
        assert pool.stats()["free"] == 3


def test_reservation_is_atomic_and_bound_to_pool_owner_generation_and_slots():
    rgb = _rgb(17)
    owner = 1 << 130
    with FramePool(2, timeout=_WAIT) as pool, FramePool(2, timeout=_WAIT) as other:
        ticket = pool.reserve(owner, "same", 2)
        foreign = other.reserve(owner, "same", 2)
        assert (ticket.slots, ticket.generation) == (foreign.slots, foreign.generation)
        assert pool.reserve(owner, "different", 1) is None
        with pytest.raises(ValueError, match="already active"):
            pool.reserve(owner, "same", 1)
        with pytest.raises(FrozenInstanceError):
            ticket.owner = 2
        with pytest.raises(ValueError, match="another pool"):
            pool.discard(foreign)
        for forged in (
            foreign,
            replace(ticket, owner=2),
            replace(ticket, key="other"),
            replace(ticket, slots=ticket.slots[::-1]),
        ):
            with pytest.raises(ValueError, match="does not match"):
                pool.writer.put(forged, 0, rgb)
        pool.writer.put(ticket, 0, rgb)
        with pytest.raises(ValueError, match="does not match"):
            pool.writer.seal(foreign, 1)
        with pytest.raises(ValueError, match="does not match"):
            pool.writer.seal(replace(ticket, owner=2), 1)
        pool.writer.seal(ticket, 1)
        pool.publish(ticket, [_hash(rgb)])
        with pool.read(ticket, 0, 1) as frames:
            pool.retire(ticket)
            assert pool.stats()["retired"] == 1
            with pytest.raises(ValueError, match="already active"):
                pool.reserve(owner, "same", 1)
            separate = pool.reserve(owner, "different", 1)
            _put_and_seal(pool, separate, _rgb(39))
            assert separate.slots != ticket.slots[:1]
            assert np.array_equal(frames[0], rgb)
            pool.discard(separate)
        newer = pool.reserve(owner, "same", 2)
        assert newer.generation > ticket.generation
        assert set(newer.slots) == set(ticket.slots)
        with pytest.raises(ValueError, match="active write reservation"):
            pool.writer.put(ticket, 0, _rgb(42))
        pool.discard(newer)


def test_live_writer_timeout_isolates_one_ticket_and_recovers_after_kill():
    context = mp.get_context("spawn")
    started, release = context.Event(), context.Event()
    with FramePool(2, timeout=0.025) as pool:
        writer = pool.writer
        ticket = pool.reserve(1, "blocked", 1)
        process = context.Process(target=_wait_inside_copy, args=(writer, ticket, started, release))
        process.start()
        try:
            assert started.wait(_WAIT)
            with pytest.raises(TimeoutError, match="ticket lock"):
                pool.publish(ticket, [_hash(_rgb(7))])
            assert pool.stats()["reserved"] == 1
            separate = pool.reserve(2, "independent", 1)
            rgb = _rgb(140)
            _put_and_seal(pool, separate, rgb)
            pool.publish(separate, [_hash(rgb)])
            with pool.read(separate, 0, 1) as frames:
                assert np.array_equal(frames[0], rgb)
        finally:
            if process.is_alive():
                process.kill()
            process.join(_WAIT)
            exitcode = process.exitcode
            process.close()
        assert exitcode == -9
        pool.discard(ticket)
        pool.retire(separate)
        assert pool.stats()["free"] == 2
    assert not writer._pixels.exists()
    assert not writer._record_path(ticket).exists()
    assert not writer._record_path(separate).exists()


def test_qualification_hashing_does_not_block_dispatch_or_expose_partial_segment(monkeypatch):
    started, release = threading.Event(), threading.Event()
    original_hash = hashlib.blake2b
    rgb = _rgb(31)
    hashes = [_hash(rgb)]

    def blocked_hash(data, *, digest_size):
        if isinstance(data, np.ndarray):
            started.set()
            if not release.wait(_WAIT):
                raise TimeoutError("test verifier was not released")
        return original_hash(data, digest_size=digest_size)

    monkeypatch.setattr(hashlib, "blake2b", blocked_hash)
    with FramePool(2, timeout=_WAIT) as pool, ThreadPoolExecutor(max_workers=1) as thread:
        ticket = pool.reserve(0, "checking", 1)
        _put_and_seal(pool, ticket, rgb)
        verification = thread.submit(pool.publish, ticket, hashes)
        try:
            assert started.wait(_WAIT)
            with pytest.raises(RuntimeError, match="not published"):
                with pool.read(ticket, 0, 1):
                    pytest.fail("unverified frame was exposed")
            with pytest.raises(RuntimeError):
                pool.discard(ticket)
            other = pool.reserve(1, "other", 1)
            assert other is not None
            pool.discard(other)
        finally:
            release.set()
        verification.result(_WAIT)
        pool.retire(ticket)


def test_close_times_out_and_unlinks_even_with_a_live_lease():
    rgb = _rgb(53)
    pool = FramePool(1, timeout=0.01)
    lease = None
    try:
        with pytest.raises(TimeoutError, match="draining"):
            with pool:
                writer = pool.writer
                ticket = pool.reserve(3, "active", 1)
                _put_and_seal(pool, ticket, rgb)
                pool.publish(ticket, [_hash(rgb)])
                lease = pool.read(ticket, 0, 1)
                (view,) = lease.__enter__()
        assert not writer._pixels.exists()
        assert not writer._record_path(ticket).exists()
        assert np.array_equal(view, rgb)
        with pytest.raises(RuntimeError, match="not open"):
            pool.reserve(3, "closed", 1)
    finally:
        if lease is not None:
            lease.__exit__(None, None, None)


def test_failed_tmpfs_allocation_releases_resources(monkeypatch):
    paths = []
    real_open = pool_module._open_fd

    def capture_file(path, flags):
        paths.append(path)
        return real_open(path, flags)

    def no_space(*args):
        raise OSError("simulated tmpfs exhaustion")

    monkeypatch.setattr(pool_module, "_open_fd", capture_file)
    monkeypatch.setattr(pool_module.os, "posix_fallocate", no_space)
    with pytest.raises(OSError, match="tmpfs exhaustion"), FramePool(1, timeout=_WAIT):
        pytest.fail("entered pool after an allocation failure")
    assert len(paths) == 1
    assert not any(path.exists() for path in paths)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"owner": False}, "owner"),
        ({"owner": 0.0}, "owner"),
        ({"key": "../key"}, "trial key"),
        ({"key": "k" * 129}, "trial key"),
        ({"generation": 0}, "generation"),
        ({"generation": True}, "generation"),
        ({"generation": 1.0}, "generation"),
        ({"slots": (0, 0)}, "slots"),
        ({"slots": (False,)}, "slots"),
        ({"slots": (0.0,)}, "slots"),
        ({"slots": (4096,)}, "slots"),
        ({"slots": tuple(range(98))}, "slots"),
        ({"_pool_id": "../pool"}, "pool identity"),
    ],
)
def test_ticket_schema_is_checked_when_received_over_a_pipe(overrides, error):
    receiver, sender = mp.Pipe(duplex=False)
    with receiver, sender, FramePool(1, timeout=_WAIT) as pool:
        ticket = pool.reserve(0, "trial", 1)
        sender.send(ticket)
        assert receiver.recv() == ticket
        sender.send(replace(ticket, **overrides))
        with pytest.raises(ValueError, match=error):
            receiver.recv()
        pool.discard(ticket)


def test_pool_wait_and_available_capacity():
    with FramePool(2, timeout=_WAIT) as pool:
        assert pool.timeout == _WAIT and pool.writer.timeout == _WAIT
        ticket = pool.reserve(0, "one", 1)
        assert pool.reserve(1, "no-space", 2) is None
        opening = _rgb(0)
        pool.writer.put(ticket, 0, opening)
        with pytest.raises(RuntimeError, match="full"):
            pool.writer.put(ticket, 1, opening)
        pool.writer.seal(ticket, 1)
        pool.publish(ticket, (_hash(opening),))
        pool.retire(ticket)
        assert pool.stats()["free"] == 2


def test_corrupt_shared_record_progress_is_rejected_and_can_be_discarded():
    with FramePool(1, timeout=_WAIT) as pool:
        ticket = pool.reserve(0, "damaged", 1)
        with pool.writer._record_path(ticket).open("r+b") as record:
            record.write(bytes([pool_module._SEALED]))
        with pytest.raises(ValueError, match="invalid progress in ticket record"):
            pool.publish(ticket, [_hash(_rgb(0))])
        pool.discard(ticket)
        assert pool.stats()["free"] == 1

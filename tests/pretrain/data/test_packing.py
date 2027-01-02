"""Pure NumPy behavior regressions for episode admission and host packing."""

import hashlib
from unittest.mock import patch

import numpy as np
import pytest

from isaacvision.models.worldtoken.actions import MASKS, advance
from isaacvision.pretrain.data import packing
from isaacvision.pretrain.data.packing import Staging, encode_episode, reference
from isaacvision.pretrain.data.pool import FramePool
from isaacvision.pretrain.data.windows import Window

_RGB = (480, 854, 3)
_SLOTS = 4


def _frame(index):
    """Return a compactly patterned full-size frame with a unique identity."""
    frame = np.full(_RGB, index, dtype=np.uint8)
    frame[0, 0] = (index, index ^ 0x5A, 255 - index)
    frame[-1, -1] = (255 - index, index, index ^ 0xA5)
    return frame


def _hash(frame):
    return hashlib.blake2b(frame, digest_size=16).hexdigest()


def _episode(pool, key="train.sample", count=20, *, scope="train", labels=None):
    """Publish count decisions plus an audit-only terminal draw."""
    ticket = pool.reserve(3, key, count + 1)
    frames = [_frame(i % 250) for i in range(count + 1)]
    for offset, frame in enumerate(frames):
        pool.writer.put(ticket, offset, frame)
    pool.writer.seal(ticket, len(frames))
    pool.publish(ticket, [_hash(frame) for frame in frames])

    labels = [0] * count if labels is None else labels
    assert len(labels) == count
    held = [0] * 12
    prior = 0
    steps = []
    for label in labels:
        steps.append(
            {
                "counts": (None, None, None),
                "valid": (False, False, False),
                "previous": prior,
                "held": held,
                "label": label,
            }
        )
        prior = MASKS[label]
        held = advance(held, prior)
    projection = {
        "steps": steps,
        "allowed": [MASKS[label] for label in sorted(set(labels))] or [0],
        "goal": {"empty": True},
    }
    episode = encode_episode(ticket, projection, slots=_SLOTS, scope=scope)
    return episode, frames


def _bytes(batch):
    return {
        name: np.ascontiguousarray(getattr(batch, name)).tobytes()
        for name in ("frames", "fields", "ids", "labels", "allowed", "previous")
    }


def test_two_windows_keep_preceding_context_and_exclude_terminal_draw():
    with FramePool(21, timeout=2) as pool:
        episode, frames = _episode(pool)
        windows = (Window(episode.ticket.key, 0, 16), Window(episode.ticket.key, 16, 20))
        packed = Staging(2, _SLOTS).gather(
            pool, {episode.ticket.key: episode}, windows, scope="train"
        )

        # The second row has 15 prior observations + 4 targets, not 16 targets.
        assert packed.frames.shape == (35, *_RGB)
        assert packed.ids[0].tolist() == [0] * 15 + list(range(1, 17))
        assert packed.ids[1].tolist() == [0] * 12 + list(range(17, 36))
        assert np.array_equal(packed.frames[16], frames[1])
        assert np.array_equal(packed.frames[-1], frames[19])
        assert not np.array_equal(packed.frames[-1], frames[20])
        assert packed.labels[0].tolist() == [0] * 16
        assert packed.labels[1].tolist() == [-1] * 12 + [0] * 4


def test_fixed_goal_is_encoded_once_per_approved_episode():
    with (
        FramePool(5, timeout=2) as pool,
        patch.object(packing, "goal_vector", wraps=packing.goal_vector) as encode,
    ):
        episode, _ = _episode(pool, count=4)
        assert len(episode) == 4
        encode.assert_called_once_with({"empty": True})


def test_short_window_left_pads_ids_and_labels_without_padding_frame_rows():
    with FramePool(5, timeout=2) as pool:
        episode, frames = _episode(pool, count=4)
        window = Window(episode.ticket.key, 0, 3)
        packed = Staging(1, _SLOTS).gather(
            pool, {episode.ticket.key: episode}, (window,), scope="train"
        )
        assert packed.frames.shape == (3, *_RGB)
        assert packed.ids.tolist() == [[0] * 28 + [1, 2, 3]]
        assert packed.labels.tolist() == [[-1] * 13 + [0, 0, 0]]
        assert np.array_equal(packed.frames, np.stack(frames[:3]))


def test_long_hold_history_crosses_window_boundary_with_validity_bits():
    held_bit = 1
    label = MASKS.index(held_bit)
    labels = [label] * 18 + [0, 0]
    with FramePool(21, timeout=2) as pool:
        episode, _ = _episode(pool, count=20, labels=labels)
        assert episode.fields.flags.c_contiguous
        assert episode.fields.flags.writeable is False
        assert episode.allowed.flags.writeable is False
        assert episode.fields[15, 3 * 128 + 6] == 1
        assert episode.fields[16, 3 * 128 + 18] > episode.fields[15, 3 * 128 + 18]
        assert episode.previous[16] == held_bit
        assert episode.previous[18] == held_bit
        assert episode.previous[19] == 0
        assert episode.fields[19, 3 * 128 + 18] == 0


def test_public_count_validity_bits_and_released_action_are_preserved():
    with FramePool(2, timeout=2) as pool:
        ticket = pool.reserve(0, "train.validity", 2)
        frames = [_frame(8), _frame(9)]
        for offset, frame in enumerate(frames):
            pool.writer.put(ticket, offset, frame)
        pool.writer.seal(ticket, 2)
        pool.publish(ticket, [_hash(frame) for frame in frames])
        item = {
            "counts": (3, None, 0),
            "valid": (True, False, True),
            "previous": 0,
            "held": [0] * 12,
            "label": 0,
        }
        episode = encode_episode(
            ticket,
            {"steps": [item], "allowed": [0], "goal": {"empty": True}},
            slots=_SLOTS,
            scope="train",
        )
        assert episode.fields[0, 4] == 1
        assert episode.fields[0, 5] == pytest.approx(3 / 999)
        assert episode.fields[0, 128 + 4] == 0
        assert episode.fields[0, 256 + 4] == 1
        assert episode.fields[0, 3 * 128 + 4] == 1
        assert episode.fields[0, 3 * 128 + 30] == 0
        assert episode.allowed[0]
        assert episode.labels.tolist() == [0]
        pool.retire(ticket)


def test_debug_episode_is_inference_only_and_cannot_mix_into_training_batch():
    with FramePool(8, timeout=2) as pool:
        debug, _ = _episode(pool, "debug.inspect", 7, scope="debug")
        assert debug.scope == "debug"
        with pytest.raises(ValueError, match="foreign"):
            Staging(1, _SLOTS).gather(
                pool, {debug.ticket.key: debug}, (Window(debug.ticket.key, 0, 3),), scope="train"
            )


def test_unpublished_or_missing_terminal_draw_never_becomes_an_episode():
    with FramePool(4, timeout=2) as pool:
        ticket = pool.reserve(0, "train.hidden", 4)
        for i in range(3):
            pool.writer.put(ticket, i, _frame(i))
        pool.writer.seal(ticket, 3)
        with pytest.raises(RuntimeError, match="not published"):
            with pool.read(ticket, 0, 2):
                pytest.fail("unpublished frames escaped")
        pool.publish(ticket, [_hash(_frame(i)) for i in range(3)])
        projection = {
            "steps": [
                {
                    "counts": (None,) * 3,
                    "valid": (False,) * 3,
                    "previous": 0,
                    "held": [0] * 12,
                    "label": 0,
                }
            ],
            "allowed": [0],
            "goal": {"empty": True},
        }
        forged = encode_episode(
            ticket,
            dict(projection, steps=projection["steps"] * 3),
            slots=_SLOTS,
            scope="train",
        )
        staging = Staging(1, _SLOTS)
        for gather in (staging.gather, reference):
            with pytest.raises(ValueError, match="terminal"):
                gather(pool, {ticket.key: forged}, (Window(ticket.key, 0, 3),), scope="train")
        pool.retire(ticket)


def test_staging_is_separate_contiguous_and_byte_equal_to_sync_reference():
    with FramePool(9, timeout=2) as pool:
        episode, _ = _episode(pool, count=8)
        windows = (Window(episode.ticket.key, 2, 7),)
        staging = Staging(1, _SLOTS)
        gathered = staging.gather(pool, {episode.ticket.key: episode}, windows, scope="train")
        sync = reference(pool, {episode.ticket.key: episode}, windows, scope="train")
        assert gathered.frames.flags.c_contiguous
        assert gathered.fields.flags.c_contiguous
        assert np.shares_memory(gathered.frames, staging.rgb)
        assert not np.shares_memory(gathered.frames, episode.fields)
        assert _bytes(gathered) == _bytes(sync)
        combined = staging.combine(gathered)
        assert combined.dtype == np.float32
        assert combined.flags.c_contiguous
        assert (
            combined.size
            == gathered.fields.size
            + gathered.ids.size
            + gathered.labels.size
            + gathered.allowed.size
        )
        before = gathered.frames.copy()
        staging.gather(
            pool, {episode.ticket.key: episode}, (Window(episode.ticket.key, 0, 3),), scope="train"
        )
        assert np.array_equal(gathered.frames, before)

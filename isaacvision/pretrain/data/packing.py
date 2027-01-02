"""Project admitted decisions, then gather compact host batches under read leases."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np

from isaacvision.models.worldtoken.features import (
    decision_fields,
    feature_width,
    goal_vector,
    legal,
)
from isaacvision.models.worldtoken.spec import CLASSES, HISTORY, RGB

from ..teacher.handoff import Projection
from .windows import Window

if TYPE_CHECKING:
    from .pool import FramePool, Ticket

SPAN = HISTORY * 2 - 1
IGNORE = -1


def _readonly(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True)
class Episode:
    """Read-only small fields and a reference to the published native RGB sequence.

    Notes:
        Only the reviewer may construct live episodes. This projection has
        no teacher snapshots, events, layout, timestamps or future targets
        in the observation array. The last draw has no label.

    Attributes:
        ticket (Ticket): Bound reservation, including the audit-only final draw.
        scope (str): One of train, debug or synthetic; debug is inference-only.
        fields (ndarray): Float32 public decision features in chronological order.
        allowed (ndarray): Boolean mask over 720 classes, fixed for the segment.
        labels (ndarray): Int64 action classes in the same order as fields.
        previous (ndarray): Int64 previous native masks used to score changes.
    """

    ticket: "Ticket"
    scope: str
    fields: np.ndarray
    allowed: np.ndarray
    labels: np.ndarray
    previous: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


def encode_episode(ticket: "Ticket", projection: Projection, *, slots: int, scope: str) -> Episode:
    """Encode the history already reconstructed from receipts by the reviewer."""
    task = goal_vector(projection["goal"])
    steps = projection["steps"]
    fields = [
        decision_fields(item["counts"], item["valid"], item["previous"], item["held"], slots, task)
        for item in steps
    ]
    return Episode(
        ticket,
        scope,
        _readonly(np.stack(fields)),
        _readonly(legal(projection["allowed"])),
        _readonly(np.array([item["label"] for item in steps], dtype=np.int64)),
        _readonly(np.array([item["previous"] for item in steps], dtype=np.int64)),
    )


@dataclass(slots=True)
class Packed:
    """A compact microbatch, valid until the staging buffer's next use.

    Notes:
        Zero IDs are padding. IDs are one-based indices into the compact
        observation arrays. Only loss positions carry labels. The action
        mask and labels are handed directly to the loss, outside N1.

    Attributes:
        frames (ndarray): Contiguous uint8 RGB, context followed by targets per row.
        fields (ndarray): Compact float32 features, a row per RGB frame.
        ids (ndarray): Integer-valued float32 indices in [0, number of draws].
        labels (ndarray): Integer-valued float32 classes, -1 for ignored targets.
        allowed (ndarray): Binary float32 public class masks by window.
        previous (ndarray): Int64 previous masks, host metrics only.
        windows (tuple): Ordered Window descriptors for private accounting.
        scope (str): Common source purpose of all windows.
    """

    frames: np.ndarray
    fields: np.ndarray
    ids: np.ndarray
    labels: np.ndarray
    allowed: np.ndarray
    previous: np.ndarray
    windows: tuple[Window, ...]
    scope: str

    def hashes(self) -> dict[str, str]:
        """Record exact byte identities for transport equivalence tests."""
        return {
            key: sha256(np.ascontiguousarray(getattr(self, key))).hexdigest()
            for key in ("frames", "fields", "ids", "labels", "allowed", "previous")
        }


def _source(episodes: Mapping[str, Episode], window: Window, scope: str) -> Episode:
    episode = episodes[window.key]
    if episode.scope != scope:
        raise ValueError("foreign episode")
    return episode


class Staging:
    """Reuse a bounded CPU gather area, independent from every shared frame lease.

    Notes:
        A single host thread owns this area. It may be reused after both
        blocking H2D calls finish. No device stream ever reads a pool slot.

    Attributes:
        slots (int): Configured record width in [4, 32].
        capacity (int): Number of windows per microbatch, 1 or 2.
        rgb (ndarray): Native uint8 compact buffer including up to 15 context draws.
        fields (ndarray): Compact float32 features including validity bits.
        small (ndarray): Float32 vector used to combine the small-field transfer.
    """

    def __init__(self, capacity: int, slots: int) -> None:
        self.slots, self.capacity = slots, capacity
        self.rgb = np.empty((capacity * SPAN, *RGB), dtype=np.uint8)
        self.fields = np.empty((capacity * SPAN, feature_width(slots)), dtype=np.float32)
        self.small = np.empty(
            self.fields.size + capacity * (SPAN + CLASSES + HISTORY), dtype=np.float32
        )

    def gather(
        self,
        pool: "FramePool",
        episodes: Mapping[str, Episode],
        windows: tuple[Window, ...],
        *,
        scope: str,
    ) -> Packed:
        """Acquire once per span; return each read lease immediately after its copy."""
        b = len(windows)
        ids = np.zeros((b, SPAN), np.float32)
        labels = np.full((b, HISTORY), IGNORE, np.float32)
        previous = np.zeros((b, HISTORY), np.int64)
        allowed = np.empty((b, CLASSES), np.float32)
        cursor = 0
        for i, w in enumerate(windows):
            ep = _source(episodes, w, scope)
            size = w.stop - w.context
            with pool.read(ep.ticket, w.context, w.stop, decisions=len(ep)) as frames:
                for j, frame in enumerate(frames):
                    np.copyto(self.rgb[cursor + j], frame, casting="no")
            self.fields[cursor : cursor + size] = ep.fields[w.context : w.stop]
            ids[i, -size:] = np.arange(cursor + 1, cursor + 1 + size)
            labels[i, -len(w) :] = ep.labels[w.start : w.stop]
            previous[i, -len(w) :] = ep.previous[w.start : w.stop]
            allowed[i] = ep.allowed
            cursor += size
        return Packed(
            self.rgb[:cursor], self.fields[:cursor], ids, labels, allowed, previous, windows, scope
        )

    def combine(self, batch: Packed) -> np.ndarray:
        """Pack features, history indices and loss operands into one blocking transfer."""
        cursor = 0
        for array in (batch.fields, batch.ids, batch.labels, batch.allowed):
            self.small[cursor : cursor + array.size] = array.ravel()
            cursor += array.size
        return self.small[:cursor]


def reference(
    pool: "FramePool",
    episodes: Mapping[str, Episode],
    windows: tuple[Window, ...],
    *,
    scope: str,
) -> Packed:
    """Independent synchronous path: address and copy each observation separately."""
    frames, fields, indices, labels, allowed, previous = [], [], [], [], [], []
    for w in windows:
        ep = _source(episodes, w, scope)
        ids, targets, pre = [], [], []
        for position in range(w.stop - SPAN, w.stop):
            if position < 0 or position < w.start - HISTORY + 1:
                ids.append(0)
            else:
                with pool.read(ep.ticket, position, position + 1, decisions=len(ep)) as frame:
                    frames.append(frame[0].copy())
                fields.append(ep.fields[position].copy())
                ids.append(len(frames))
            if position >= w.stop - HISTORY:
                targets.append(ep.labels[position] if position >= w.start else IGNORE)
                pre.append(ep.previous[position] if position >= w.start else 0)
        indices.append(ids)
        labels.append(targets)
        allowed.append(ep.allowed.copy())
        previous.append(pre)
    return Packed(
        np.stack(frames),
        np.stack(fields),
        np.asarray(indices, dtype=np.float32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(allowed, dtype=np.float32),
        np.asarray(previous, dtype=np.int64),
        windows,
        scope,
    )

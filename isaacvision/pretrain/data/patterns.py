"""Known, non-game inputs for transport, optimizer and restart comparisons."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import blake2b
from typing import Any, Literal, Protocol, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from isaacvision.gym.bridge.actions import CTRL
from isaacvision.models.worldtoken.actions import CLASSES, advance
from isaacvision.models.worldtoken.spec import RGB

from ..runtime.artifacts import canonical, digest
from ..scenario.permissions import permissions
from ..teacher.handoff import Projection, ProjectionStep
from .packing import Episode, encode_episode
from .pool import FramePool, Ticket
from .windows import Window

_TASKS = (
    ({"verb": "pickup", "object": "key"}, ("move",), (8,) * 10 + (1,) * 5 + (0,)),
    ({"verb": "drop", "object": "card"}, ("move", "Ctrl"), (CTRL,) * 28 + (0, 8, 8, 0)),
    ({"empty": True}, ("move",), (4, 4, 3, 0)),
    ({"verb": "strafe_fire", "object": "enemy"}, ("move", "shoot"), (129, 132, 128, 8, 0)),
)


class _PatternSettings(Protocol):
    @property
    def queue_timeout(self) -> float: ...
    @property
    def auxiliary_slots(self) -> int: ...


def known_projection(number: int) -> Projection:
    goal, groups, actions = _TASKS[number]
    allowed = permissions(groups)
    previous, held = 0, [0] * 12
    steps = []
    for index, action in enumerate(actions):
        unknown = number == 2 and index == 0
        steps.append(
            ProjectionStep(
                counts=[index, None if unknown else number, 0],
                valid=[True, not unknown, True],
                previous=previous,
                held=held,
                label=CLASSES[action],
            )
        )
        previous = action
        held = advance(held, action)
    return Projection(goal=dict(goal), allowed=list(allowed), steps=steps)


def pattern(number: int, step: int) -> NDArray[np.uint8]:
    """Nonconstant pixels with distinct edges, channels and temporal identity."""
    y, x = np.indices(RGB[:2], dtype=np.uint16)
    pixels = np.empty(RGB, dtype=np.uint8)
    pixels[:, :, 0] = x * 3 + y + 27 * number + step
    pixels[:, :, 1] = (x ^ y) + 11 * step
    pixels[:, :, 2] = 255 - y + 19 * number + 5 * step
    return pixels


def pattern_windows() -> tuple[tuple[Window, ...], tuple[Window, ...]]:
    a, b, c, d = (f"synthetic.{i}" for i in range(len(_TASKS)))
    first = (
        Window(a, 0, 16),
        Window(b, 0, 16),
        Window(b, 16, 32),
        Window(b, 15, 31),
        Window(c, 0, 4),
        Window(d, 0, 5),
        Window(a, 4, 11),
        Window(b, 30, 32),
    )
    return first, first[4:] + first[:4]


class _PatternCursor(TypedDict):
    step: int
    inputs: dict[str, str]
    next: list[dict[str, Any]]
    targets: int
    unique: int
    training_eligible: Literal[False]


def committed_cursor(
    identities: dict[str, str], reports: Sequence[Mapping[str, Any]]
) -> _PatternCursor:
    """Reconcile the executed slices and denominators with the preregistered schedule."""
    schedule = pattern_windows()
    for index, report in enumerate(reports):
        rows = [row for part in report["microbatches"] for row in part["windows"]]
        expected = schedule[index]
        if (
            report["step"] != index + 1
            or canonical(rows) != canonical([asdict(window) for window in expected])
            or report["targets"] != sum(map(len, expected))
        ):
            raise ValueError("synthetic sample identifiers, count or order differ")
    return _cursor(identities, len(reports), schedule)


def pattern_cursor(identities: dict[str, str], step: int) -> _PatternCursor:
    return _cursor(identities, step, pattern_windows())


def _cursor(
    identities: dict[str, str], step: int, batches: tuple[tuple[Window, ...], ...]
) -> _PatternCursor:
    return _PatternCursor(
        step=step,
        inputs=identities,
        next=[asdict(w) for w in batches[step]] if step < len(batches) else [],
        targets=sum(len(w) for ws in batches[:step] for w in ws),
        unique=len(
            {(w.key, i) for ws in batches[:step] for w in ws for i in range(w.start, w.stop)}
        ),
        training_eligible=False,
    )


@contextmanager
def patterns(
    settings: _PatternSettings, *, interrupted: bool = False
) -> Generator[tuple[FramePool, dict[str, Episode], dict[str, str]]]:
    """Create a fresh address space; the sample IDs are independent of slot generations."""
    episodes, identities = {}, {}
    capacity = sum(len(actions) + 1 for _, _, actions in _TASKS) + 1
    with FramePool(capacity, timeout=settings.queue_timeout) as pool:
        writer = pool.writer
        for i in range(len(_TASKS)):
            data = known_projection(i)
            key = f"synthetic.{i}"
            n = len(data["steps"])
            # The fresh pool is sized for every registered sequence and is not shared yet.
            ticket = cast(Ticket, pool.reserve(i, key, n + 1))
            hashes = []
            for step in range(n + 1):
                frame = pattern(i, step)
                writer.put(ticket, step, frame)
                hashes.append(blake2b(frame, digest_size=16).hexdigest())
            writer.seal(ticket, n + 1)
            pool.publish(ticket, hashes)
            episodes[key] = encode_episode(
                ticket,
                data,
                slots=settings.auxiliary_slots,
                scope="synthetic",
            )
            identities[key] = digest(dict(data=data, rgb=hashes))
        yield pool, episodes, identities
        for episode in episodes.values():
            pool.retire(episode.ticket)
        stats = pool.stats()
        # The interruption case intentionally leaves one unpublished draw.
        # Context exit, not an approval or a retry, must reclaim it.
        if (
            stats["readers"]
            or stats["reserved"] != int(interrupted)
            or stats["free"] != pool.capacity - int(interrupted)
        ):
            raise RuntimeError("unexpected synthetic reservation or live lease")
    if pool.stats()["free"] != pool.capacity:
        raise RuntimeError("synthetic pool was not emptied on close")

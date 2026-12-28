"""Separate visible bomb layers from the basement tutorial strokes.

Only the twelve full stacks reproduced across v24 and both v28 captures
qualify. Each requires a measured body, one or two foreground layers, a
persistent shadow and a light. This supplies no bomb type or phase evidence.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

import numpy as np

from isaacvision.dataset.replay import ReplayError

from .. import CONFIG
from ..io import canonical, decode, digest, read
from ..replay.validation import effect_mask
from ..room import tutorial_floor
from . import bomb_phases

_TABLE = CONFIG / "bomb-floor.jsonl"
_SHA = "fc9ca20ed71429b38e07dc0e73a2ee732ec5e4a32109f6d5a0439b0196ecda73"
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"
_SHADOW, _LIGHT = ("d0-t0-n2",), ("d3-t2-n2",)


@dataclass(frozen=True, slots=True)
class _Control:
    stack: str
    ink: str
    edits: str


@cache
def _controls():
    raw = read(_TABLE, 8192)
    if digest(raw) != _SHA:
        raise ReplayError("AL-SYS-02", "changed bomb floor calibration")
    stacks = dict(bomb_phases.body_stacks())
    counts = Counter(s.body.box for s in stacks.values())
    by_stack, by_box = {}, {}
    for row in map(decode, raw.splitlines()):
        control = _Control(row["stack"], row["ink"], row["edits"])
        pose = stacks.get(control.stack)
        # Import can check consistency with the B geometry only while no
        # calibrated clear and obscured stacks share a single envelope.
        if pose is None or pose.body.box != tuple(row["box"]) or counts[pose.body.box] != 1:
            raise ReplayError("AL-SYS-02", "ambiguous bomb floor calibration")
        by_stack[pose] = control
        by_box[pose.body.box] = control.stack
    if len(by_stack) != 12 or len(by_box) != 12:
        raise ReplayError("AL-SYS-02", "incomplete bomb floor calibration")
    return MappingProxyType(by_stack), MappingProxyType(by_box)


def expected_stack(box):
    """Check compatibility with an already proven B box; never infer a room from the box."""
    return _controls()[1].get(box)


def measure(game, pose, replay):
    """Verify all seven nonempty removals of foreground, shadow and light.

    The foreground is the complete source previously checked by
    bomb_phases.measure(), including any spark. On the tutorial area, its
    removal must have no effect under any combination of shadow and light.
    The floor itself must still contribute at every sample in start_room().
    """
    control = _controls()[0].get(pose)
    if control is None:
        return None
    try:
        area = tutorial_floor.tutorial_area(game)
    except ValueError as exc:
        raise ReplayError("AL-ROOM-04", "missing tutorial floor control") from exc
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    foreground = tuple(f"d{n}-t0-n2" for n, _, _ in pose.ranges)
    illumination = (_SHADOW, _LIGHT, _SHADOW + _LIGHT)
    edits = (foreground, *illumination, *(ids + foreground for ids in illumination))
    contributions = []
    strokes = [rgb[area].tobytes()]
    for ids in edits:
        mask = effect_mask(replay.ablate_primitives(*ids), "bomb tutorial")
        background = replay.without_primitives_rgb(*ids)
        if type(background) is not bytes or len(background) != rgb.size:
            raise ReplayError("AL-RPL-02", "invalid bomb floor background")
        restored = np.frombuffer(background, np.uint8).reshape(rgb.shape)
        if not np.array_equal(mask, np.any(restored != rgb, axis=2)):
            raise ReplayError("AL-RPL-02", "inconsistent bomb floor ablation")
        contributions.append([int(mask.sum()), digest(mask.tobytes()), digest(rgb[mask].tobytes()),
                              digest(background)])
        strokes.append(restored[area].tobytes())
    if (strokes[0] != strokes[1] or strokes[2:5] != strokes[5:]
            or digest(strokes[0]) != control.ink or digest(background) != _EMPTY
            or digest(canonical(contributions)) != control.edits):
        raise ReplayError("AL-RPL-02", "unverified bomb lighting or tutorial occlusion")
    return control.stack, (background, control.ink)

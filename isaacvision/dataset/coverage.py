"""Coverage accounting for selected, independently certified dataset views."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeAlias

import numpy as np

from isaacvision.contracts.world import WorldLabel

from .views import (
    HUD_LOCAL_ROUTES,
    HUD_PARENT_TASKS,
    HUD_SUBJECT_VERSION,
    LOCAL_WORLD_HEADS,
    PixelBox,
    validate_pixel_box,
)

WORLD_LANES = (*tuple(label.value for label in WorldLabel), "landing_shadows", "creeps")
SPLITS = ("train", "validation", "test")
WORLD_BIN_THRESHOLDS = (6, 12, 20, 32, 50, 80)
WORLD_BIN_QUOTAS = (
    (1_280, 160, 160), (5_760, 720, 720), (14_720, 1_840, 1_840),
    (20_480, 2_560, 2_560), (14_720, 1_840, 1_840), (5_760, 720, 720),
    (1_280, 160, 160),
)
WORLD_POSITIVE_LANES = ("player", "projectile", "landing_shadows", "indicator", "creeps")
ROOM_PURPOSE_QUOTAS = MappingProxyType({
    "representative": 12_000, "doors": 4_000, "entrances_decor_flow": 2_000,
    "scrolling_complex": 2_000, "visual_interference": 4_000,
})
ROOM_SPLIT_QUOTAS = (19_200, 2_400, 2_400)
ROOM_GEOMETRY_TASK = "TG-6A-GEOMETRY"
ROOM_GEOMETRY_SUBJECT = "room_geometry"
MIN_REUSED_FRAMES = 20_000
MIN_REUSED_ROOM_FRACTION = (5, 6)
DOOR_TRANSITION = "door_transition"
WORLD_MINIMA = MappingProxyType({
    "high_N": 80, "high_N_frames": 400, "no_attack_effects": 1,
    "positive_frames": 5_000, "positive_held_out": 500,
})
LOCAL_HEAD_QUOTAS = MappingProxyType({
    "icons": 128_000, "units": 96_000, "objects": 80_000, "effects": 96_000,
})
ViewKey: TypeAlias = tuple[str, str, str, str]

_VIEWS = ("B", "E", "A", "D")
_ORIGINS = ("controlled", "human")
_SCREEN = "TG-1-SCREEN"
_WORLD = "TG-B-WORLD"
_ROOM = ("TG-6A-ROOM", "TG-6B-DOORS-ENTR")
_ROOM_GEOMETRY = (ROOM_GEOMETRY_TASK, _ROOM[1], _WORLD)


def room_fraction_minimum(room_frames: int) -> int:
    """Return the three-view minimum due to the fraction of all selected controlled E."""
    if type(room_frames) is not int or room_frames < 0:
        raise ValueError("room_frames must be a non-negative integer")
    numerator, denominator = MIN_REUSED_ROOM_FRACTION
    return (numerator * room_frames + denominator - 1) // denominator


def _overlapping(boxes: np.ndarray, areas: np.ndarray) -> int:
    """Count directed self-area overlap with at most 256×256 pairs in memory."""
    covered = np.zeros(len(boxes), dtype=np.bool_)
    for start in range(0, len(boxes), 256):
        ids = np.arange(start, min(start + 256, len(boxes)))
        for other_start in range(0, len(boxes), 256):
            unresolved = ids[~covered[ids]]
            if not len(unresolved):
                break
            other = np.arange(other_start, min(other_start + 256, len(boxes)))
            a, b = boxes[unresolved, None], boxes[None, other]
            w = np.maximum(0, np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]))
            h = np.maximum(0, np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]))
            qualifies = (4 * w * h >= areas[unresolved, None]) & (unresolved[:, None] != other)
            covered[unresolved] = np.any(qualifies, axis=1)
    return int(np.count_nonzero(covered))


def world_load(boxes: dict[str, list[tuple[int, int, int, int]]]) -> dict:
    """Compute N, K, S, O, L and the fixed bin using the 21 complete-model routes.

    All lane keys are required, including proven empty lanes. Boxes are 854×480
    half-open pixel xyxy; repeated geometry is allowed for independently
    certified instances. This function neither proves instance identity nor
    infers emptiness for missing lanes.
    """
    if type(boxes) is not dict or boxes.keys() != set(WORLD_LANES):
        raise ValueError("world load requires all 21 lanes and no unknown lanes")
    rectangles = []
    k = 0
    for lane in WORLD_LANES:
        entries = boxes[lane]
        if type(entries) is not list:
            raise ValueError(f"world lane {lane} must contain a list of boxes")
        k += bool(entries)
        for box in entries:
            rectangles.append(validate_pixel_box(box))
    n = len(rectangles)
    s = o = 0
    if n:
        array = np.asarray(rectangles, dtype=np.int32)
        sides = array[:, 2:] - array[:, :2]
        s = int(np.count_nonzero(sides.min(axis=1) <= 8))
        if n > 1:
            o = _overlapping(array, sides.prod(axis=1, dtype=np.int32))
    load = n + (s + o) // 2 + 2 * max(k - 1, 0)
    return {"N": n, "K": k, "S": s, "O": o, "L": load, "bin": bisect_right(WORLD_BIN_THRESHOLDS, load)}


@dataclass(frozen=True, slots=True)
class CoverageFrame:
    """Frame metadata used by the coverage audit, after independent verification.

    Notes:
        A frame declaration cannot grant certification. A selected view still
        needs the independently supplied task/subject acceptance sets. World
        geometry is used only if the certified B view was actually selected.

    Attributes:
        origin (str): ``controlled`` or ``human``.
        split (str): ``train``, ``validation`` or ``test``.
        playable (bool): The accepted screen task's playable result.
        dedicated (bool): Dedicated test; excluded from view quotas.
        scene_group (str | None): Independent scene ID for class-level reporting.
        world_boxes (dict[str, list[PixelBox]] | None): Certified B model-grid
            boxes; required only when B itself is selected.
        room_purpose (str | None): Key in ROOM_PURPOSE_QUOTAS for qualifying
            controlled complete or auxiliary E views; exactly one primary
            purpose. Required for qualifying controlled E views and ignored
            for human views.
    """

    origin: str
    split: str
    playable: bool
    dedicated: bool = False
    scene_group: str | None = None
    world_boxes: dict[str, list[PixelBox]] | None = None
    room_purpose: str | None = None

    def __post_init__(self) -> None:
        if type(self.origin) is not str or self.origin not in _ORIGINS:
            raise ValueError("unknown origin")
        if type(self.split) is not str or self.split not in SPLITS:
            raise ValueError("unknown split")
        if type(self.playable) is not bool or type(self.dedicated) is not bool:
            raise ValueError("playable and dedicated must be booleans")
        if self.scene_group is not None and (type(self.scene_group) is not str or not self.scene_group):
            raise ValueError("invalid scene group")
        if self.room_purpose is not None and (
            type(self.room_purpose) is not str or self.room_purpose not in ROOM_PURPOSE_QUOTAS
        ):
            raise ValueError("unknown room purpose")


def view_requirements(key: ViewKey) -> tuple[tuple[str, ...], str | None]:
    """Return the parent task groups and optional local head for one view key."""
    _, view, subject, route = key
    if view == "B" and subject == "frame" and route == "world":
        return (_WORLD,), None
    if view == "E" and subject == "frame" and route == "room":
        return (*_ROOM, ROOM_GEOMETRY_TASK, _WORLD), None
    if view == "E" and subject == ROOM_GEOMETRY_SUBJECT and route == "room":
        return _ROOM_GEOMETRY, None
    if view == "A":
        parts = subject.split("/")
        if (len(parts) == 3 and parts[0] == HUD_SUBJECT_VERSION
                and parts[1] in HUD_LOCAL_ROUTES and HUD_LOCAL_ROUTES[parts[1]] == route
                and parts[2]):
            return (HUD_PARENT_TASKS[parts[1]],), "icons"
    if view == "D" and subject != "frame" and route in LOCAL_WORLD_HEADS:
        return (_WORLD,), LOCAL_WORLD_HEADS[route]
    raise ValueError(f"invalid dataset view key {key!r}")


def audit_controlled_coverage(
    frames: dict[str, CoverageFrame], selected_views: Iterable[ViewKey], *,
    passed_frame_tasks: AbstractSet[tuple[str, str]],
    passed_local_views: AbstractSet[ViewKey],
    proved_conditions: AbstractSet[tuple[str, str]] = frozenset(),
    approved_geometry_only: AbstractSet[str] = frozenset(),
) -> dict:
    """Audit fixed quotas against finalized view selections and trusted passes.

    A selection key is ``(frame_uid, B/E/A/D, subject, route)``. B uses
    ``frame/world`` and full E uses ``frame/room``; auxiliary geometry E uses
    ``room_geometry/room``. Both require ``ROOM_GEOMETRY_TASK``, doors and
    the checked world (even if B is deduplicated). Auxiliary E must also be
    listed in ``approved_geometry_only`` after independent approval and cannot
    share a frame with a checked full room task or another E selection.
    Qualifying controlled full and auxiliary E both count toward room splits,
    purposes and three-way reuse; full-only and geometry-only accounting is
    reported separately. Human and directed views never earn controlled
    quotas, and auxiliary E alone does not prove a door transition. A/D use the
    subject and route produced by the crop index. Only selected A/D keys proven
    on their *actual* model input may appear in ``passed_local_views``.
    Derivation requires the accepted parent task independently of whether that
    frame is selected for B. ``proved_conditions`` accepts B-frame
    ``no_attack_effects`` evidence and reports ``door_transition`` as an
    audit count for selected controlled B with both complete room tasks.
    Supply passes from the external certifier and a view index after
    actual-input deduplication. This audit never produces certifications or
    training eligibility.
    """
    world_bins = {origin: {split: [0] * 7 for split in SPLITS} for origin in _ORIGINS}
    view_counts = {origin: {view: 0 for view in _VIEWS} for origin in _ORIGINS}
    lane_instances = {origin: dict.fromkeys(WORLD_LANES, 0) for origin in _ORIGINS}
    lane_groups = {origin: {lane: set() for lane in WORLD_LANES} for origin in _ORIGINS}
    controlled_parents = {view: set() for view in _VIEWS}
    positives = {lane: dict.fromkeys(SPLITS, 0) for lane in WORLD_POSITIVE_LANES}
    room_purposes = dict.fromkeys(ROOM_PURPOSE_QUOTAS, 0)
    room_splits = dict.fromkeys(SPLITS, 0)
    room_full_splits = dict.fromkeys(SPLITS, 0)
    room_geometry_only = {origin: dict.fromkeys(SPLITS, 0) for origin in _ORIGINS}
    controlled_geometry = set()
    local_heads = dict.fromkeys(LOCAL_HEAD_QUOTAS, 0)
    seen = set()
    rejected = {}
    auxiliary = []
    dedicated = high_n = low_clear = door_transitions = 0
    for number, key in enumerate(selected_views):
        if type(key) is not tuple or len(key) != 4 or any(
            type(part) is not str or not part or not part.isascii() or not part.isprintable() or " " in part
            for part in key
        ):
            raise ValueError("invalid selected view key")
        if key in seen:
            raise ValueError(f"duplicate selection {key!r}")
        seen.add(key)
        uid, view, subject, _ = key
        groups, head = view_requirements(key)
        frame = frames.get(uid)
        if type(frame) is not CoverageFrame:
            raise ValueError(f"selected view has no known frame: {uid}")
        if frame.dedicated:
            dedicated += 1
            continue
        missing = [task for task in (_SCREEN, *groups) if (uid, task) not in passed_frame_tasks]
        if not frame.playable:
            missing.append("playable")
        if head is not None and key not in passed_local_views:
            missing.append("local_input")
        if view == "E" and subject == ROOM_GEOMETRY_SUBJECT:
            if (uid, _ROOM[0]) in passed_frame_tasks:
                missing.append("conflict:full_room_checked")
            if uid not in approved_geometry_only:
                missing.append("unapproved_geometry_only")
            # A full E key can arrive later in an unordered selection. Verify
            # streaming sets now and retain only the facts needed at EOF.
            auxiliary.append((
                number, key, frame.origin, frame.split, missing, frame.room_purpose,
            ))
            continue
        if missing:
            rejected[number] = {"key": key, "missing": missing}
            continue

        controlled = frame.origin == "controlled"
        view_counts[frame.origin][view] += 1
        if controlled:
            controlled_parents[view].add(uid)
        if view == "B":
            boxes = frame.world_boxes
            if boxes is None:
                raise ValueError(f"selected B frame has no model-grid boxes: {uid}")
            load = world_load(boxes)
            world_bins[frame.origin][frame.split][load["bin"]] += 1
            for lane, entries in boxes.items():
                lane_instances[frame.origin][lane] += len(entries)
                if entries and frame.scene_group is not None:
                    lane_groups[frame.origin][lane].add(frame.scene_group)
            if controlled:
                high_n += load["bin"] == 6 and load["N"] >= WORLD_MINIMA["high_N"]
                low_clear += load["bin"] == 0 and (uid, "no_attack_effects") in proved_conditions
                door_transitions += ((uid, DOOR_TRANSITION) in proved_conditions
                                     and all((uid, task) in passed_frame_tasks for task in _ROOM))
                for lane in WORLD_POSITIVE_LANES:
                    positives[lane][frame.split] += bool(boxes[lane])
        elif controlled and view == "E":
            if frame.room_purpose is None:
                raise ValueError(f"selected controlled E frame has no primary purpose: {uid}")
            room_splits[frame.split] += 1
            room_full_splits[frame.split] += 1
            room_purposes[frame.room_purpose] += 1
        elif controlled and head is not None:
            local_heads[head] += 1

    for number, key, origin, split, missing, purpose in auxiliary:
        uid = key[0]
        if (uid, "E", "frame", "room") in seen:
            missing.append("conflict:multiple_E")
        if missing:
            rejected[number] = {"key": key, "missing": missing}
            continue
        if origin == "controlled" and purpose is None:
            raise ValueError(f"selected controlled E frame has no primary purpose: {uid}")
        room_geometry_only[origin][split] += 1
        if origin == "controlled":
            controlled_geometry.add(uid)
            room_splits[split] += 1
            room_purposes[purpose] += 1
    b, e, a, d = (controlled_parents[view] for view in _VIEWS)
    all_e = e | controlled_geometry
    reused = len(b & all_e & (a | d))
    reused_full_room = len(b & e & (a | d))
    reused_geometry_only = len(b & controlled_geometry & (a | d))
    gaps = {}

    def require(quota: str, actual: int, minimum: int) -> None:
        if actual < minimum:
            gaps[quota] = {"actual": actual, "minimum": minimum}

    for bin_index, targets in enumerate(WORLD_BIN_QUOTAS):
        for split, target in zip(SPLITS, targets):
            actual = world_bins["controlled"][split][bin_index]
            quota = f"B.bin{bin_index}.{split}"
            if actual < target:
                gaps[quota] = {"actual": actual, "minimum": target}
            elif actual > target:
                gaps[quota] = {"actual": actual, "maximum": target}
    require(f"B.bin6.N>={WORLD_MINIMA['high_N']}", high_n, WORLD_MINIMA["high_N_frames"])
    require("B.bin0.no_attack_effects", low_clear, WORLD_MINIMA["no_attack_effects"])
    for lane, counts in positives.items():
        require(f"B.positive.{lane}.total", sum(counts.values()), WORLD_MINIMA["positive_frames"])
        for split in ("validation", "test"):
            require(f"B.positive.{lane}.{split}", counts[split], WORLD_MINIMA["positive_held_out"])
    for split, target in zip(SPLITS, ROOM_SPLIT_QUOTAS):
        require(f"E.{split}", room_splits[split], target)
    for purpose, target in ROOM_PURPOSE_QUOTAS.items():
        require(f"E.purpose.{purpose}", room_purposes[purpose], target)
    for head, target in LOCAL_HEAD_QUOTAS.items():
        require(f"local.{head}", local_heads[head], target)
    require("reuse.total", reused, MIN_REUSED_FRAMES)
    require("reuse.E_fraction", reused, room_fraction_minimum(len(all_e)))
    return {
        "view_counts": view_counts, "world_bins": world_bins,
        "world_positive_frames": positives, "world_lane_instances": lane_instances,
        "world_independent_scenes": {
            origin: {lane: len(groups) for lane, groups in lanes.items()}
            for origin, lanes in lane_groups.items()
        },
        "world_special_counts": {"high_N": high_n, "no_attack_effects": low_clear,
                                 DOOR_TRANSITION: door_transitions},
        "room_purposes": room_purposes, "room_splits": room_splits,
        "room_full_splits": room_full_splits,
        "room_geometry_only": room_geometry_only, "local_heads": local_heads,
        "reused_frames": reused, "reused_full_room_frames": reused_full_room,
        "reused_geometry_only_frames": reused_geometry_only,
        "rejected_selections": [rejected[i] for i in sorted(rejected)], "dedicated_selections": dedicated,
        "gaps": gaps, "quotas_met": not gaps and not rejected,
    }

"""Measure visible bomb bodies in the reproduced mixed dry-room presentations.

The complete draw stack limits the supported compositions. Each body, spark
and ambient sprite must also have its own verified projection and ablation.
Neither an entity number nor a Pulse key can supply a variant or flashing label.
"""

import struct
from dataclasses import dataclass

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..replay.materials import rectangles
from ..replay.ownership import spans
from ..visual import screen
from . import bomb_phases


@dataclass(frozen=True)
class _Stack:
    layout: tuple[int, int, int]
    wall: int
    slot: int
    props: int
    origin: tuple[int, int]
    contributions: str
    geometry: str
    map_icon: bool = False


# Full IVG1 signatures include the depth of every quad, tints, all producers,
# the complete HUD and the final transfer. The second digest is computed over
# (draw, triangle, final mask, final RGB under the mask) for the extra actors.
# The third binds the ordered, measured player, bomb and projectile boxes,
# including any clipping by the HUD, for revalidation without a renderer.
_STACKS = {
    screen.MAP_ROOM: _Stack(
        (18, 9, 13), 6, 0, 1, (115, 240),
        "14d7a34b3a83ba783034bacd79ff65285871bb1c1fd821ca0a15403608c1b360",
        "3e2145d7eff212458dc31e52349330f808b2eec877898cea77899351a78c39fb", True),
    "09f238bf03007ec5a91ce02a775d51e2509034f21688a69811ffb534b4a0e8b0": _Stack(
        (25, 9, 23), 6, 0, 7, (115, 240),
        "9c14393b24a27e85ed18d3ad0162b4b1e229cc2127bb40be5a79b16325e06544",
        "835667c51bfb52d974329dc8a56ca1ea17e1c940a27588e6a2682c8b7081fb57"),
    "56cfe622c8b30b3598cd2a2f022e1bdfd78c1ebee07005b34ff4cc2bead76405": _Stack(
        (44, 11, 41), 7, 0, 4, (115, 240),
        "862d3c8c2045b26c37b5bdb401fcdc6603e63f1a5a9de43cb3a2195c654b3603",
        "aa1c4d23e295a24a552f1243b25b566510091c2d424072a0b39b2069a13d8b08"),
    "16ee72fa3664f708c64c00e0699311685baa469ed107c9cbcb0fc820b0877705": _Stack(
        (23, 10, 11), 6, 1, 2, (427, 84),
        "03e8fc4bfdef7a6229b25c48e56e4a884f53e797091aaa951171c09a293f8b1f",
        "6e3d6000198863a5827a7fbc44c17518d2239e05a44047c675c96fe2d053dbcc"),
    "d818d6a85d487e613dac4dda3ebb1f474dc403eaa672c07b16bf01aa47dcf740": _Stack(
        (23, 10, 11), 6, 1, 2, (427, 84),
        "28a777446c68311eb19c525bcc92f7c94447de45888b3e6d0f73b475eb40150e",
        "5880178cab05c7b28f801e587ad597a685d6f6b5cfad0b74542e558615a6ae16"),
}
_BUG = "gfx/effects/effect_021_tiny bug.png"
_FLY = "gfx/effects/effect_033_tiny fly.png"
_ATLAS = "gfx/bulletatlas.png"
_SPARK_UV = {17: (0, 0, 32, 32), 19: (32, 0, 64, 32), 25: (0, 32, 32, 64)}


def _require(condition, message, rule="AL-ENU-01"):
    if not condition:
        raise ReplayError(rule, message)


def check_geometry(lanes, *, stack=None):
    """Require a measured set and return its dry doorway, or None for an isolated bomb."""
    if stack is None and bomb_phases.isolated_geometry(lanes):
        return None
    checksum = digest(canonical([lanes[name] for name in ("player", "bomb", "projectile")]))
    allowed = _STACKS.values() if stack is None else (stack,)
    doors = {(candidate.layout[1] - 2, candidate.slot) for candidate in allowed
             if candidate.geometry == checksum}
    _require(len(doors) == 1,
             "unverified mixed bomb geometry", "AL-RPL-03")
    return doors.pop()


def measured_stack(trace, snap, materials, floor):
    """Recognize the complete stack, including the map variant's extra HUD draw."""
    layers, draws = materials["draws"], snap["draws"]
    if not any(entry == screen.SPARK for entry in layers):
        return None
    try:
        stack = _STACKS.get(digest(canonical(draw_signatures(trace, draws))))
    except ValueError as exc:
        raise ReplayError("AL-ENU-01", "invalid mixed bomb stack") from exc
    _require(stack is not None and floor["status"] == "matched" and floor["draw"] == 4
             and not floor.get("water_transfer"), "unsupported mixed bomb stack")
    if stack.map_icon:
        screen.map_room_layers(snap, trace, materials)
    else:
        _require(screen.check_layout(materials, floor, snapshot=snap, trace=trace) == stack.layout,
                 "unexpected mixed bomb layout")
        screen.check_geometry(trace, draws, *stack.layout)
    return stack


def partition(snap, obs, materials, stack, shots, extra):
    """Partition the player, all atlas batches, paired bombs and ambient draws."""
    _require(shots["status"] == "candidate" and shots["projectiles"],
             "unverified mixed projectile batches")
    expected = {1: ((stack.layout[2], 0, 4),)}
    for shot in shots["projectiles"]:
        source = shot["source"]
        _require(source not in expected and source not in extra, "crossed mixed projectile")
        expected[source] = ((shot["draw"], shot["first"], 2),)
    for group in snap["draw_groups"]:
        source = group["source"]
        if source in extra:
            _require(source not in expected, "repeated additional source")
            expected[source] = spans(group)
    _require(all((e.get("overlay_animation"), e.get("overlay_frame")) == ("", -1)
                 for e in obs["entities"] if e["source"] != 1), "unverified additional overlay")
    # No unmarked part of an actor batch may be treated as a background draw.
    remaining = set()
    for draw, entry in enumerate(materials["draws"]):
        if entry == screen.SPARK or screen.screen_source(entry) in (
                _ATLAS, _BUG, _FLY, screen.BOMB, screen.PLAYER):
            remaining.update((draw, j) for j in range(0, snap["draws"][draw]["triangles"], 2))
    for ranges in expected.values():
        for n, start, count in ranges:
            _require(count in (2, 4) and start % 2 == 0, "partial actor quad")
            for first in range(start, start + count, 2):
                _require((n, first) in remaining, "repeated or misplaced actor quad")
                remaining.remove((n, first))
    _require(not remaining, "unclaimed mixed actor quad")
    return expected


def _projections(entity, ranges, layers, arrays, stack):
    """Check source anchors in model pixels, including horizontally flipped flies."""
    x, y = round(2 * entity["screen_x"]), round(2 * entity["screen_y"])
    _require(abs(x - 2 * entity["screen_x"]) <= .001 and abs(y - 2 * entity["screen_y"]) <= .001,
             "unverified mixed actor origin")
    n, first, count = ranges[0]
    quad = first // 2
    if entity["type"] == 4:
        # screen._spark_pairs already checks both uploads, marker channels,
        # adjacent draw addresses, UV, dimensions and (-22,-20) displacement.
        _require(ranges == ((n, 0, 2), (n + 1, 0, 2))
                 and screen.screen_source(layers[n]) == screen.BOMB and layers[n + 1] == screen.SPARK
                 and rectangles(arrays[n + 1][2], 2, (128, 64)) == [_SPARK_UV[entity["animation_frame"]]],
                 "unverified bomb and spark pair")
        return ((n, 0, (x - 32, y - 46, x + 32, y + 18)),
                (n + 1, 0, (x - 54, y - 66, x + 10, y - 2)))
    # FUN_007b0e80:1893,1911,1920; only the observed ambient Idle
    # appearances are excluded. Wall Bug reuses the Tiny Bug animation.
    _require(entity["type"] == 1000 and len(ranges) == 1, "unexpected mixed effect")
    if entity["variant"] in (21, 68):
        _require(screen.screen_source(layers[n]) == _BUG and count == 2
                 and (n < stack.wall) == (entity["variant"] == 68), "unverified ambient bug")
        return ((n, first, (x - 8, y - 8, x + 8, y + 8)),)
    _require(entity["variant"] == 33 and screen.screen_source(layers[n]) == _FLY
             and count == 4 and quad % 2 == 0, "unverified ambient fly")
    u, = struct.unpack_from("<f", arrays[n][2][3], quad * 48)
    _require(u in (.25, .5), "unknown fly orientation")
    left = x - (18 if u == .5 else 14)
    return ((n, first, (left, y - 12, left + 32, y + 20)),
            (n, first + 2, (left, y - 48, left + 32, y - 16)))


def measure(trace, obs, materials, stack, expected, extra, replay):
    """Return only bomb body boxes, after joint and per-layer RGB ablations.

    Call after the source partition, raw tint markers, track and crop checks.
    The two masks are disjoint in these stacks. One measured fly body is
    completely occluded; its shadow still has a contribution.
    """
    arrays = [v[2] for k, v in records(trace) if k == "draw"]
    entities = {e["source"]: e for e in obs["entities"]}
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    results, contributions = {}, []
    for source in sorted(extra):
        entity = entities[source]
        projections = _projections(entity, expected[source], materials["draws"], arrays, stack)
        ids, components = [], []
        for n, first, rect in projections:
            xy = rectangles(arrays[n][0], 3, (2, 2))
            _require(first // 2 < len(xy) and xy[first // 2] == rect, "displaced actor projection")
            key = primitive_id(n, first, 2)
            native, mask = replay.ablate_primitives(key)
            l, t, r, b = rect
            _require(np.array_equal(native, mask) and 0 <= l < r <= 854 and 0 <= t < b <= 480
                     and mask.sum() == mask[t:b, l:r].sum(), "actor mask outside projection", "AL-RPL-03")
            contributions.append((n, first, digest(mask.tobytes()), digest(rgb[mask].tobytes())))
            ids.append(key)
            components.append(mask)
        union = np.logical_or.reduce(components)
        _require(union.any() and union.sum() == sum(m.sum() for m in components)
                 and all(np.array_equal(union, mask) for mask in replay.ablate_primitives(*ids))
                 and all(np.array_equal(union, mask) for mask in replay.ablate(f"entity-{source}")),
                 "separate layers disagree with joint contribution", "AL-RPL-02")
        if entity["type"] == 4:
            body, spark = components
            _require(body.any() and spark.any(), "missing bomb body or spark", "AL-RPL-03")
            results[source] = tight_box(body)
    _require(results and digest(canonical(sorted(contributions))) == stack.contributions,
             "unverified mixed sprite occlusion or final RGB", "AL-RPL-03")
    return results

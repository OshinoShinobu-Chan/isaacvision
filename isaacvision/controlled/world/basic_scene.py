"""Shared full-frame evidence for measured dry rooms.

This proof only applies after the independent screen gate and IVG1 inventory
verification. A changed layer, unsupported projection or unexplained source
rejects the composition before an empty detector lane can be constructed.
"""

import struct
from pathlib import Path

import numpy as np

from isaacvision.dataset.coverage import WORLD_LANES
from isaacvision.dataset.replay import ReplayError

from ..effects import (
    bomb_absence,
    bomb_floor,
    bomb_phases,
    bomb_templates,
    creep_templates,
    effect_volleys,
    landing_templates,
    pure_volleys,
    shot_occlusion,
    target_templates,
)
from ..effects.creep_edits import pool_batch
from ..effects.projectile_templates import inspect_projectiles, origin_matches
from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..replay.draw_templates import draw_signatures
from ..replay.materials import material_report
from ..replay.validation import checked_spans, effect_mask
from ..room import ambient, door_poses, dry_room, lower_door
from ..room.door_templates import inspect_open_doors, inspect_window_doors
from ..room.doors import inspect_doors
from ..room.floor import inspect_floor
from ..room.surface_evidence import geometry, surface_evidence
from ..room.tutorial_floor import inspect_tutorial_floor, start_room
from ..visual.animation_layers import inspect_layers, layer_index
from ..visual.assets import upload_index
from ..visual.screen import (
    check_geometry,
    check_input_frame,
    check_layout,
    trinket_background,
    trinket_stack,
)
from . import bed_templates, pedestals

_ENUM = "AL-ENU-01"
# Per-draw signatures cover the producers, clears, sampled data, vertices,
# transforms, blend state and final copy. Counters are a separately measured
# six-draw block. No pixel, seed, episode, run, room or instance hash selects
# a class. The projectile layout has variable, separately verified batches.
_LAYOUTS = {
    (13, 10, 11): "4e3dd8c47796d24c0bcef41a8289716ef73c1b601cd3a1cf87b2645c13ee05aa",
    (14, 10, 12): "11027d9c732bb44d44d3b8216ae57cfa785710b3df18286a209dcf1ac66ea65c",
}
# FUN_004127f0:147, FUN_007a91c0:47: dedicated shadow material and
# surface. Only two measured producer signatures are supported, both with
# the exact same 24 subsequent draws as the player-only composition. Each
# pins the joint mask, visible RGB and background RGB under that mask.
_SHADOW_PAIR = {
    "17a4c9beef2a2246489b88adf0cef55cef6e0e8e0ad7143a5da86f63b2b54782": (
        "3ed170c57c249208e9a0d9c1a98cf3ec37e2a49376549c3c674257b475411727",
        "7d74abec74a54d98edf1a60466e827f9ee3c61071c5936196e3ab557c7ef502b",
        "bb1e086702481e959aaa70e40db92ff29bdea6270dbebfb9b00e96de16eafe16"),
    "7fcce28b9e92ea6f0413601388901238feb1eeae227e50b8fabe74175f692e92": (
        "c586ef3b25be950f0a0439d62f3197ade474ab4d9ea7597281bc5dfc41870589",
        "6a1f8fca0ea34181e7f0dd438afb4896ec8c58e5f1830de80fc7a82c65afcfcf",
        "7efe55bd880a787f1e01512bf905627f527ea01a6f382a29f4804a4ffaf0798a"),
}
_WITHOUT_SHADOW_PASS = "a80b14bd91d3c2923fa48759b216d04a4115811b706134e78372af9ed11b5733"
_COUNTERS = frozenset((
    "67276b93675985c5005bbadd307c09d0d5c530c8a328840565270bf4ab01f953",
    "6a0c657f3ef99a5dbc71203bb3d5ccfa0b951e77369087e7b586a248624bd692",
    "2c8eb3f89e97ea8a28de7facd1abd12b22b56ccb05663a766331492fd6cd40da",
    "89987d88aa33e3f8f17de932f2b163e5e387a8d009bca75fb2d79858e247e3f3",
    "7dce0787825485e83b5f0508772e29c592133cec1277faa4909796259c9944b0",
    "1880895d5520a02a06f6d5bb3b798edb8e2a68929a770236d33f56c020db9bc8",
))
_DOORS = {
    0: (6, (45, 214, 87, 264), (27, 190, 93, 288)),
    2: (7, (767, 218, 809, 264), (761, 192, 837, 290)),
    3: (8, (401, 424, 451, 466), (377, 418, 475, 480)),
}


def _require(condition, message, rule=_ENUM):
    if not condition:
        raise ReplayError(rule, message)


def _projectile_batch(count):
    """Check variable batch sizes and exact depth progression before comparison.

    In both independent captures the shadow target starts at depth -1, and
    the projectile batch follows 13 world quads. Each quad advances one f32
    depth step, including the following player and lighting passes.
    """
    _require(1 <= count <= 128, "unsupported projectile batch size")
    depths = [-1.]
    for _ in range(15 + count):
        depths.append(struct.unpack("<f", struct.pack("<f", depths[-1] - .01))[0])
    batches = {0: (0, count + 1), 11: (13, count), 12: (13 + count, 2), 13: (15 + count, 1)}

    def normalize(draw, vertices, arrays):
        if draw not in batches:
            return vertices, arrays
        start, size = batches[draw]
        pos = arrays.get(0)
        _require(vertices == 6 * size and pos and pos[:3] == (3, 0x1406, 0)
                 and len(pos[3]) == vertices * 12, "unsupported batch vertex count")
        xy = bytearray()
        for i, (point, z) in enumerate(struct.iter_unpack("<8sf", pos[3])):
            _require(z == depths[start + i // 6], "unverified batch depth order")
            xy.extend(point)
        if draw in (0, 11):
            # inspect_shadows / inspect_projectiles independently verify each
            # quad's positions, UV, color, constants and source association.
            return 0, {k: (*a[:3], b"") for k, a in arrays.items()}
        return vertices, {**arrays, 0: (*pos[:3], bytes(xy))}

    return normalize


def _composition(trace, draws, layout):
    _require(layout in _LAYOUTS and len(draws) == layout[0] + 12,
             "unverified basic-room layer sequence")
    try:
        if layout == (14, 10, 12) and any(draws[n]["triangles"] == 8 for n in (6, 7, 8)):
            # With two extra door layers the shot batch begins at depth
            # step 15. Bind every vertex, including all subsequent depths,
            # before exposing either the window or a replacement address.
            window = door_poses.window(trace, draws)
            _require(window is not None and window.world is not None,
                     "unverified shutter and projectile stack")
            return None, window
        normalize = _projectile_batch(draws[11]["triangles"] // 2) if layout[2] == 12 else None
        sig = draw_signatures(trace, draws, normalize=normalize)
    except ReplayError:
        raise
    except ValueError as exc:
        raise ReplayError(_ENUM, "invalid basic-room draw stream") from exc
    if layout == (13, 10, 11) and sig[0] in _SHADOW_PAIR:
        _require(digest(canonical(sig[1:])) == _WITHOUT_SHADOW_PASS,
                 "unverified layers after the persistent shadows")
        return _SHADOW_PAIR[sig[0]], None
    window = door_poses.match(sig)
    if window is not None:
        return None, window
    _require(digest(canonical(sig[:-9] + sig[-3:])) == _LAYOUTS[layout]
             and digest(canonical(sig[-9:-3])) in _COUNTERS, "unverified basic-room materials or state")
    return None, None


def _shadow_only(obs, shadows, replay, template):
    """Separate two proven persistent projections from visible body sources."""
    items = shadows["shadows"]
    _require(shadows["status"] == "candidate" and
             [(s["draw"], s["first"], s["source"]) for s in items] == [(0, 0, 2), (0, 2, 3), (0, 4, 1)],
             "missing persistent projection or player shadow")
    # inspect_shadows verifies the complete producer, composite and unique
    # observed origins. Veto conflicting overlay or body tracks here too.
    entities = obs["entities"]
    _require(len(entities) == 3 and {e["source"] for e in entities} == {1, 2, 3}
             and all((e.get("animation"), e.get("animation_frame"), e.get("overlay_animation"),
                      e.get("overlay_frame")) == ("", -1, "", -1)
                     and type(e.get("overlay_frame")) is int for e in entities if e["source"] != 1),
             "unexplained entity without a body")
    ids = ("d0-t0-n2", "d0-t2-n2")
    native, mask = replay.ablate_primitives(*ids)
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    _require(mask.shape == (480, 854) and native.dtype == mask.dtype == np.bool_
             and np.array_equal(native, mask) and mask.sum() == 352
             and (digest(mask.tobytes()), digest(rgb[mask].tobytes())) == template[:2],
             "unverified joint shadow contribution")
    background = np.frombuffer(replay.without_primitives_rgb(*ids), np.uint8).reshape(rgb.shape)
    _require(np.array_equal(np.any(background != rgb, axis=2), mask)
             and digest(background[mask].tobytes()) == template[2],
             "unexpected background under the persistent shadows", "AL-RPL-02")
    for s in items[:2]:
        x, y, right, bottom = s["box"]
        part = np.zeros_like(mask)
        part[y:bottom, x:right] = mask[y:bottom, x:right]
        _require(geometry(part, part) == s["contribution"], "individual and joint shadows disagree", "AL-RPL-02")
    return {**obs, "entities": [e for e in entities if e["source"] == 1]}


def _inventory(obs, snapshot, player, *, displays=None, purse=False, pools=(), phase=None, target=False, stomp=False,
               bed=False):
    """Veto contradictions; a matching offline list alone proves no visual fact."""
    _require(type(snapshot.get("source_channels")) is int and snapshot["source_channels"] == 2
             and "protected_sources" not in obs
             and obs.get("has_water") is False and type(obs.get("players")) is int
             and obs["players"] == 1, "unaccounted grid or tint source")
    dry_room.check_start_grid(obs)
    expected = {1: ((player, 0, 4),)}
    if bed:
        _require(player == 12 and not (target or stomp or phase or pools or displays or purse),
                 "unexpected furniture partition")
        expected[2] = ((11, 0, 2),)
    elif target or stomp:
        _require(target != stomp and player == (13 if target else 12)
                 and phase is None and not pools and displays is None and not purse,
                 "unexpected effect partition")
        expected[2] = ((12, 0, 2),) if target else ((11, 0, 4),)
    elif phase is not None:
        _require(player == 11 + len(phase.ranges) and not pools and displays is None and not purse,
                 "unexpected single bomb partition")
        expected[2] = phase.ranges
    elif pools:
        _require(player == 12 and displays is None and not purse and len(pools) in (1, 2)
                 and snapshot["draws"][5]["triangles"] == 2 * len(pools), "unsupported pool partition")
        expected.update({i + 2: ((5, i * 2, 2),) for i in range(len(pools))})
    elif purse:
        _require(player == 11 and displays is None, "unsupported costume partition")
        expected[1] = ((11, 0, 2), (12, 0, 2), (13, 0, 2))
    elif displays is not None:
        _require(player == 16 and set(displays) == {2, 3, 4, 5}, "unsupported display partition")
        expected.update(displays)
    elif player == 12:
        triangles = snapshot["draws"][11]["triangles"]
        _require(type(triangles) is int and 2 <= triangles <= 256 and not triangles % 2,
                 "incomplete projectile batch")
        # Same-depth sprites can be drawn in reverse source order. Require
        # an exact partition and let the atlas proof rebind every source.
        _require(type(snapshot.get("draw_groups")) is list, "missing draw groups")
        for group in snapshot["draw_groups"]:
            ranges = checked_spans(group, "projectile source")
            source = group["source"]
            if source is None or source == 1:
                continue
            _require(source not in expected and len(ranges) == 1
                     and ranges[0][0] == 11 and ranges[0][2] == 2, "ambiguous projectile source")
            expected[source] = ranges
        _require(len(expected) == triangles // 2 + 1
                 and {v[0][1] for k, v in expected.items() if k != 1} == set(range(0, triangles, 2)),
                 "incomplete projectile source partition")
    return _partition(obs, snapshot, expected)


def _partition(obs, snapshot, expected):
    """Require exactly one complete group per body and per remaining surface."""
    entities = obs.get("entities")
    _require(type(entities) is list and len(entities) == len(expected)
             and all(type(e) is dict and all(type(e.get(k)) is int for k in (
                 "source", "type", "variant", "subtype", "animation_frame", "overlay_frame"))
                     for e in entities)
             and {e["source"] for e in entities} == set(expected), "unaccounted entity")
    owner = next(e for e in entities if e["source"] == 1)
    _require(owner["type"] == 1 and owner.get("overlay_animation") == "HeadDown"
             and owner["overlay_frame"] == 0, "unverified player overlay")
    for entity in entities:
        if entity["source"] != 1:
            overlay = ("Alternates", 0) if (entity["type"], entity["variant"]) == (5, 100) else ("", -1)
            _require((entity.get("overlay_animation"), entity["overlay_frame"]) == overlay,
                     "unverified actor overlay")
    # Unmarked spans must cover exactly the remaining known draws, once.
    draws, groups = snapshot["draws"], snapshot.get("draw_groups")
    _require(type(groups) is list, "missing draw groups")
    other = set(range(len(draws))) - {i for ranges in expected.values() for i, _, _ in ranges}
    seen = set()
    for group in groups:
        ranges = checked_spans(group, "source")
        source = group["source"]
        if source is None:
            _require(len(ranges) == 1, "mixed unmarked draw")
            n, start, count = ranges[0]
            _require(n in other and start == 0 and draws[n]["triangles"] == count
                     and group["id"] == f"unresolved-{n}-0",
                     "incomplete or duplicated surface draw")
            other.remove(n)
        else:
            _require(source not in seen and expected.get(source) == ranges
                     and group["id"] == f"entity-{source}", "ambiguous source ranges")
            seen.add(source)
    _require(not other and seen == set(expected), "incomplete layer ownership")
    return expected


def _purse_layers(lookup):
    """Bind the one extra WalkDown layer between the measured body and head."""
    def resolve(sprite, animation, frame):
        result = lookup(sprite, animation, frame)
        if (sprite, animation, frame) != ("gfx/001.000_Player.anm2", "WalkDown", 0):
            return result
        costume = lookup("gfx/characters/139_moms purse.anm2", animation, frame)
        if (result.get("status") != "candidate" or costume.get("status") != "candidate"
                or costume.get("layers") != [{
                    "sheet": "gfx/characters/costumes/costume_139_momspurse.png",
                    "crop": [0, 64, 32, 96]}]):
            return {"status": "unresolved", "reason": "unverified_purse_costume", "layers": []}
        return {**result, "layers": result["layers"] + costume["layers"]}
    return resolve


def _visible_geometry(masks, box):
    item = geometry(*masks)
    _require(item["box_px"] == box and item["mask_sha256"] == item["native_mask_sha256"],
             "missing or displaced visible layer", "AL-RPL-03")
    return item


def _visible(replay, keys, box):
    return _visible_geometry(replay.ablate_primitives(*keys), box)


def _shutter_geometry(replay, window, ids, *, shots=()):
    """Prove all four layers, including a possibly hidden background."""
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)

    def record(mask):
        visible = geometry(mask, mask)
        if not visible["changed_rgb"]:
            return []
        return [visible["box_px"], visible["changed_rgb"], visible["mask_sha256"],
                digest(rgb[mask].tobytes())]

    parts = [record(effect_mask(replay.ablate_primitives(key), "door layer")) for key in ids]
    joint = effect_mask(replay.ablate_primitives(*ids), "whole door")
    group = effect_mask(replay.ablate(f"unresolved-{window.draw}-0"), "door group")
    _require(np.array_equal(group, joint), "door group and primitive masks disagree", "AL-RPL-02")
    background = replay.without_primitives_rgb(*ids)
    restored = np.frombuffer(background, np.uint8).reshape(rgb.shape)
    _require(np.array_equal(np.any(rgb != restored, axis=2), joint),
             "unexpected background behind the door", "AL-RPL-02")
    if window.clear is not None:
        _require(shots, "missing projectile and shadow controls")
        clean = replay.without_primitives_rgb(*shots)
        background = replay.without_primitives_rgb(*ids, *shots)
        plain = np.frombuffer(clean, np.uint8).reshape(rgb.shape)
        bare = np.frombuffer(background, np.uint8).reshape(rgb.shape)
        _require(digest(clean) == window.clear and np.array_equal(np.any(plain != bare, axis=2), joint)
                 and np.array_equal(rgb[joint], plain[joint]) and np.array_equal(restored[joint], bare[joint]),
                 "projectile or shadow changed the shutter control", "AL-RPL-02")
    else:
        _require(not shots, "unexpected projectile and shadow controls")
    _require(digest(background) == window.without, "unexpected background behind the door", "AL-RPL-02")
    _require(digest(canonical([parts, record(joint)])) == window.contribution,
             "unverified shutter appearance or occlusion", "AL-ROOM-02")
    return _visible_geometry((joint, joint), window.box)


def _doors(open_doors, replay, *, offset=0, window=None, shots=()):
    _require(open_doors["status"] == "candidate" and len(open_doors["doors"]) == 3
             and {d["slot"] for d in open_doors["doors"]} == set(_DOORS),
             "incomplete basic-room door templates", "AL-ROOM-02")
    result = []
    for door in open_doors["doors"]:
        draw, interior, frame = _DOORS[door["slot"]]
        draw += offset
        if window is not None and door["slot"] == window.slot:
            _require(draw == window.draw and door["state"] == "shutters"
                     and door["ranges"] == [[draw, i, 2] for i in range(0, 8, 2)],
                     "incomplete four-layer door")
            ids = [primitive_id(*span) for span in door["ranges"]]
            result.append({**door, "contribution": _shutter_geometry(replay, window, ids, shots=shots)})
            continue
        _require(door["ranges"] == [[draw, 0, 2], [draw, 2, 2]], "unaccounted door layer")
        ids = [primitive_id(*span) for span in door["ranges"]]
        for key, box in zip(ids, (interior, frame), strict=True):
            _visible(replay, [key], box)
        result.append({**door, "contribution": _visible(replay, ids, frame)})
    measured = {**open_doors, "doors": result}
    if window is not None:
        measured["stack"] = window.stack
    return measured


def _shot_boxes(shots, expected, obs, *, mixed=False, effect=False, pure=False):
    _require(shots["status"] == "candidate" and len(shots["projectiles"]) == len(expected) - 1,
             "unverified projectile atlas or source count")
    origins = {e["source"]: e for e in obs["entities"]}
    boxes = {}
    for tile in shots["projectiles"]:
        source = tile["source"]
        _require(source != 1 and source not in boxes
                 and expected.get(source) == ((tile["draw"], tile["first"], 2),),
                 "crossed or duplicated projectile source")
        obs_item = origins[source]
        _require(origin_matches(tile["box"], obs_item["animation_frame"],
                                 obs_item["screen_x"], obs_item["screen_y"], mixed=mixed, effect=effect, pure=pure),
                 "projectile projection disagrees with its marked origin")
        # The 32×32 atlas tile has a 12×12 opaque envelope, drawn at 2×.
        x, y, r, b = tile["box"]
        boxes[source] = (x + 20, y + 20, r - 20, b - 20)
    return boxes


def _basic_shot_occlusion(replay, boxes, stencils):
    """Account for the measured two-shot crossing separately from the opaque HUD."""
    hud, support = stencils
    # _projectile_batch bounds the number of projections by 128. Each
    # envelope is the interior of a verified, in-frame 64x64 atlas quad.
    counts = np.zeros(hud.shape, np.uint8)
    for x, y, r, b in boxes.values():
        counts[y:b, x:r] += support
    shared = counts > 1
    if not shared.any():
        return stencils
    # Removing either sprite alone leaves the same eight pixels. Removing
    # both must reveal the background under their complete union. Never
    # assign the shared area to either individual ablation.
    _require(len(boxes) == 2 and shared.sum() == 8 and not (hud & (counts > 0)).any(),
             "unverified projectile overlap", "AL-RPL-03")
    left, right = sorted(boxes.values())
    _require((right[0] - left[0], right[1] - left[1]) == (20, 6),
             "unverified projectile crossing", "AL-RPL-03")
    native, joint = replay.ablate_primitives("d11-t0-n2", "d11-t2-n2")
    _require(np.array_equal(native, joint) and np.array_equal(joint, counts > 0),
             "missing joint projectile support", "AL-RPL-03")
    return shared, support


def _targets(replay, expected, shots, *, origin=(427, 370), stencils=None):
    world = {lane: [] for lane in WORLD_LANES}
    x, y = origin
    for source, ranges in sorted(expected.items()):
        ids = [primitive_id(draw, i, 2) for draw, first, count in ranges
               for i in range(first, first + count, 2)]
        if source == 1:
            _visible(replay, ids[:1], (x - 18, y - 16, x + 18, y + 4))
            if len(ids) == 3:
                _visible(replay, ids[1:2], (409, 356, 425, 372))
            _visible(replay, ids[-1:], (x - 28, y - 62, x + 28, y - 12))
            contribution = _visible(replay, ids, (x - 28, y - 62, x + 28, y + 4))
        else:
            _require(stencils is not None, "missing projectile support", "AL-RPL-03")
            masks = replay.ablate_primitives(*ids)
            box = dry_room.visible_shot(stencils, shots[source], masks)
            contribution = _visible_geometry(masks, box)
        # A group and all its proven body triangles must be equivalent.
        # Never add the persistent shadow, which has its own projection.
        _require(contribution == geometry(*replay.ablate(f"entity-{source}")),
                 "body group and primitive masks disagree", "AL-RPL-02")
        world["player" if source == 1 else "projectile"].append(contribution["box_px"])
    return world


def scene_proof(game: Path, visual: dict, *, icons=None):
    """Build the independently replayable proof used by world and room rules."""
    uploads, lookup = upload_index(visual), layer_index(game, visual)

    def prove(evidence, replay):
        check_input_frame(evidence, replay.model_rgb)
        trace = replay_stream(evidence)
        snap, obs = evidence.snapshot, evidence.observation["offline_candidates"]
        draws, groups = snap["draws"], snap.get("draw_groups")
        _require(type(groups) is list, "missing draw groups")
        _require(24 <= len(draws) <= 35 or len(draws) in (37, 38, 56), "unsupported basic-room draw count")
        floor = inspect_floor(trace, draws, obs)
        materials = material_report(trace, draws, uploads, floor)
        if len(draws) in (32, 33):
            # A doorway inventory provides neither a room type nor a complete
            # world inventory. In particular, do not construct empty lanes.
            return {"lower_door": lower_door.measure(
                game, trace, snap, obs, materials, floor, uploads, lookup, replay)}
        displays, purse, pools, shadow_pair, window = None, False, (), None, None
        empty = decorations = projectile_layout = pure_stack = None
        volley = effect_volleys.match(trace, snap, materials)
        shot_controls = effect_volleys.controls(volley) if volley else ()
        phase = (bomb_phases.match_single(trace, snap, materials) if len(draws) == 26
                 else bomb_phases.match(trace, snap, materials))
        absent = bomb_absence.match(trace, snap, materials) if phase is None else None
        stomp = volley.lane == "landing_shadows" if volley else landing_templates.stack(trace, draws) is not None
        bed = bed_templates.stack(trace, draws) is not None
        isolated = phase or absent
        mixed = None if isolated else bomb_templates.measured_stack(trace, snap, materials, floor)
        if volley:
            _require(not (mixed or isolated or bed), "conflicting effect volley stack")
            layout = check_layout(materials, floor, trace=trace, snapshot=snap)
            _require(layout == volley.layout, "changed effect volley layout")
            check_geometry(trace, draws, *layout)
            if volley.lane == "creeps":
                pools = pool_batch(trace, draws, groups)
                _require(pools, "unverified effect volley pool", "AL-FX-04")
        elif isolated:
            layout = check_layout(materials, floor, trace=trace, snapshot=snap)
            player = 11 + len(isolated.ranges)
            _require(layout == (player + 2, 10, player), "unexpected isolated bomb layout")
            check_geometry(trace, draws, *layout)
        elif mixed is not None:
            layout = mixed.layout
        elif trinket_stack(trace, draws):
            layout = trinket_background(materials, floor)
            purse = layout == (15, 10, 11)
        elif (empty := dry_room.empty_layout(trace, snap, materials, floor)) is not None:
            layout, slot, props, anchor, decorations, empty_stack = empty
        elif (projectile_layout := dry_room.projectile_layout(trace, snap, materials, floor)) is not None:
            layout, anchor, decorations, projectile_stack = projectile_layout
        else:
            _require(len(draws) != 38, "unsupported basic-room draw count")
            layout = check_layout(materials, floor, trace=trace, snapshot=snap)
            if layout in ((18, 10, 16), dry_room.DISPLAY_LAYOUT):
                displays = pedestals.measured_stack(trace, draws)
            elif layout == pure_volleys.SINGLE_LAYOUT:
                pure_stack = pure_volleys.find(trace, draws)
                _require(pure_stack == pure_volleys.SINGLE_STACK, "unverified single-door volley")
            elif layout == (14, 11, 12):
                pools = pool_batch(trace, draws, groups)
                _require(pools, "unverified floor effect stack", "AL-FX-04")
            elif not (stomp or bed) and layout != target_templates.LAYOUT and not dry_room.supported(layout):
                shadow_pair, window = _composition(trace, draws, layout)
                if layout == (14, 10, 12) and window is None:
                    pure_stack = pure_volleys.find(trace, draws)
            check_geometry(trace, draws, *layout)
        if shadow_pair:
            walls, shadows = surface_evidence(trace, draws, obs, uploads, floor, materials, replay)
            obs = _shadow_only(obs, shadows, replay, shadow_pair)
        dry = mixed is not None or empty is not None or projectile_layout is not None or dry_room.supported(layout)
        target = volley.lane == "indicator" if volley else layout == target_templates.LAYOUT
        origin = (427, 370)
        floor_control = None
        if volley:
            dry_room.check_start_grid(obs)
            shots = inspect_projectiles(trace, draws, obs, uploads, groups, additional_sources=frozenset({2}),
                                        effect_stack=volley.stack)
            sources = effect_volleys.partition(volley, trace, snap, obs, shots)
            expected = _partition(obs, snap, sources)
        elif mixed is not None:
            origin = mixed.origin
            entities = obs.get("entities")
            _require(type(entities) is list and 1 <= len(entities) <= 129
                     and all(type(e) is dict and type(e.get("type")) is int
                             and type(e.get("source")) is int for e in entities),
                     "incomplete mixed entity inventory")
            extra = frozenset(e["source"] for e in entities if e["type"] in (4, 1000))
            shots = inspect_projectiles(trace, draws, obs, uploads, groups, additional_sources=extra)
            sources = bomb_templates.partition(snap, obs, materials, mixed, shots, extra)
            expected = _partition(obs, snap, sources)
            doorway = dry_room.background(game, trace, snap, obs, layout, materials, uploads, lookup, replay,
                                          slot=mixed.slot, count=mixed.props, origin=origin)
        elif projectile_layout is not None:
            origin = anchor
            doorway = dry_room.background(game, trace, snap, obs, layout, materials, uploads, lookup, replay,
                                          slot=decorations.slot, count=decorations.props, origin=origin)
            extra = frozenset(e["source"] for e in obs["entities"] if e["type"] == 1000)
            shots = inspect_projectiles(trace, draws, obs, uploads, groups, additional_sources=extra,
                                        ambient_stack=projectile_stack)
            _require(shots["status"] == "candidate" and len(extra) == decorations.sources,
                     "unverified projectile or ambient source")
            sources = ambient.partition(decorations, layout[2], groups, obs["entities"],
                                        projectiles=shots["projectiles"])
            expected = _partition(obs, snap, sources)
        elif empty is not None:
            origin = anchor
            sources = ({1: ((layout[2], 0, 4),)} if decorations is None else
                       ambient.partition(decorations, layout[2], groups, obs.get("entities")))
            expected = _partition(obs, snap, sources)
            doorway = dry_room.background(game, trace, snap, obs, layout, materials, uploads, lookup, replay,
                                          slot=slot, count=props, origin=origin)
        elif dry:
            shots = None if displays else inspect_projectiles(trace, draws, obs, uploads, groups, pure_stack=pure_stack)
            sources, origin, doorway = dry_room.prepare(
                game, trace, snap, obs, layout, materials, uploads, lookup, shots, replay, displays=displays)
            expected = _partition(obs, snap, sources)
        elif absent is not None:
            floor_control = bomb_absence.measure(absent, trace, snap, obs, visual, lookup, replay)
            # Only tagged bodies belong to the source partition. Preserve
            # the original observation for both surface and layer checks.
            tagged = obs if absent.body else {**obs, "entities": obs["entities"][:1]}
            expected = _inventory(tagged, snap, layout[2], phase=absent if absent.body else None)
        else:
            expected = _inventory(obs, snap, layout[2], displays=displays.ranges if displays else None,
                                  purse=purse, pools=pools, phase=phase, target=target, stomp=stomp, bed=bed)
        layers = inspect_layers(_purse_layers(lookup) if purse else lookup, trace, draws, groups, obs, uploads)
        required_layers = set(expected)
        _require(layers.keys() == {f"entity-{n}" for n in required_layers},
                 "incomplete or extra sprite layers")
        additions = {}
        if stomp:
            landing = landing_templates.measure(trace, snap, materials, obs, lookup, uploads, replay,
                                                volley=volley, shots=shot_controls)
            _require(layers["entity-2"] == {"status": "unresolved", "reason": "invalid_quad"},
                     "unexpected general atlas result for transparent stomp body")
            required_layers.remove(2)
        if displays is not None:
            additions["displays"], display_boxes = pedestals.measure_displays(
                evidence, replay, trace, lookup, uploads, icons, displays)
            required_layers.difference_update(range(2, 2 + len(displays.parts)))
        _require(all(layers.get(f"entity-{n}", {}).get("status") == "candidate" for n in required_layers),
                 "incomplete or unresolved sprite layers")
        if bed:
            bed_box = bed_templates.measure(trace, snap, materials, obs, lookup, uploads, replay)
        if pools:
            if volley or digest(canonical(draw_signatures(trace, draws))) == creep_templates.POOL_CONTROL:
                additions["creeps"] = creep_templates.measure_lower_pool(
                    trace, snap, materials, obs, replay, pools, volley=volley, shots=shot_controls)
            else:
                additions["creeps"] = creep_templates.measure_pools(replay, obs, pools)
            _require(additions["creeps"], "empty pool proof", "AL-FX-04")
        bombs = {}
        if phase is not None:
            bombs = {2: bomb_phases.measure(phase, obs, replay)}
            additions["isolated_bomb"] = True
            control = bomb_floor.measure(game, phase, replay)
            if control is not None:
                additions["bomb_floor"], floor_control = control
        elif mixed is not None:
            bombs = bomb_templates.measure(trace, obs, materials, mixed, expected, extra, replay)
            # Ambient actors have been checked, including the fly's own
            # shadow layer. Only bombs, shots and the player feed draw 0.
            expected = {n: ranges for n, ranges in expected.items() if n not in extra}
            obs = {**obs, "entities": [e for e in obs["entities"]
                                       if e["source"] in expected or e["source"] in bombs]}
        reticle = (target_templates.measure(trace, snap, materials, obs, replay, volley=volley, shots=shot_controls)
                   if target else None)
        if reticle is not None:
            floor_control = reticle.unlit, reticle.stroke_rgb
        if projectile_layout is not None:
            actors = {s: spans for s, spans in expected.items() if s not in extra}
            shot_keys = {s: primitive_id(*actors[s][0]) for s in sorted(actors) if s != 1}
            background_sources = {s: spans for s, spans in expected.items() if s == 1 or s in extra}
            ambient_ids = ambient.measure(decorations, background_sources, obs["entities"], replay,
                                          shots=tuple(shot_keys.values()))
            expected = actors
            obs = {**obs, "entities": [e for e in obs["entities"] if e["source"] in expected]}
        elif decorations is not None:
            ambient.measure(decorations, expected, obs["entities"], replay)
            obs = {**obs, "entities": [e for e in obs["entities"] if e["source"] == 1]}
        if volley:
            # The complete partition included the effect. Its body/light or
            # warning is now accounted for separately from the persistent pass.
            expected = {k: v for k, v in expected.items() if k != 2}
            boxes = _shot_boxes(shots, expected, obs, effect=True)
        elif isolated or empty is not None:
            expected = {1: expected[1]}
            boxes = {}
        elif displays is not None or pools or target or stomp or bed:
            # Narrow only after every non-player layer has been accounted
            # for. Keep the complete stream in the persistent-shadow scan.
            expected = {1: expected[1]}
            if not stomp:
                obs = {**obs, "entities": [e for e in obs["entities"] if e["source"] == 1]}
            boxes = {}
        else:
            if not dry:
                shots = inspect_projectiles(trace, draws, obs, uploads, groups, pure_stack=pure_stack)
            boxes = _shot_boxes(shots, expected, obs, mixed=mixed is not None, pure=pure_stack is not None)
        offset = int(bool(pools) or target)
        background = mixed or decorations
        wall = background.wall if background is not None else layout[1] - 3 if dry else 5 + offset
        if not shadow_pair:
            walls, shadows = surface_evidence(trace, draws, obs, uploads, floor, materials, replay)
        shadow_sources = {1, 2, 3} if shadow_pair else set(expected) | set(bombs)
        if absent is not None:
            shadow_sources.add(2)
        _require(walls["status"] == "candidate" and len(walls["walls"]) == 4
                 and {(w["draw"], w["first"]) for w in walls["walls"]} == {(wall, i) for i in range(0, 8, 2)}
                 and shadows["status"] == "candidate" and len(shadows["shadows"]) == len(shadow_sources)
                 and {s["source"] for s in shadows["shadows"]} == shadow_sources,
                  "unresolved wall or persistent shadow")
        if volley:
            persistent = [(s["draw"], s["first"]) for s in shadows["shadows"] if s["source"] != 1]
            _require(persistent == [(0, 2 * n) for n in range(volley.shots)],
                     "incomplete effect volley shadow controls")
        masks = replay.ablate_primitives(primitive_id(5 if target else 4, 0, 2))
        _visible_geometry(masks, (89, 58, 765, 422))
        stencils = None
        if boxes:
            stencils = dry_room.shot_stencils(trace, draws, layout[0],
                                              map_icon=projectile_layout is not None or
                                              (mixed is not None and mixed.map_icon),
                                              question=projectile_layout is not None)
            if not dry and not volley:
                _require(layout == (14, 10, 12), "unverified projectile stack")
                stencils = _basic_shot_occlusion(replay, boxes, stencils)
        if projectile_layout is not None:
            world = _targets(replay, {1: expected[1]}, {}, origin=origin)
            world["projectile"] = shot_occlusion.measure(
                decorations, draws, layout[0], replay, boxes, shot_keys, ambient_ids, stencils)
            dry_room.check_projectile_stack(projectile_stack, doorway, walls, world)
            additions["projectile_stack"] = projectile_stack
        else:
            world = _targets(replay, expected, boxes, origin=origin, stencils=stencils)
        world["bomb"] = list(bombs.values())
        if bed:
            world["prop"] = [bed_box]
        if reticle is not None:
            world["indicator"] = [reticle.box]
        if stomp:
            world["landing_shadows"] = [landing]
        if mixed is not None:
            bomb_templates.check_geometry(world, stack=mixed)
        if displays is not None:
            world["pedestal_item"] = display_boxes
        if pools:
            world["creeps"] = [part["box_px"] for part in additions["creeps"]]
        if volley:
            effect_volleys.check_geometry(world, additions.get("creeps"), volley=volley)
        if pure_stack is not None:
            pure_volleys.check_control(pure_stack, world, materials, shadows, replay)
            additions["pure_stack"] = pure_stack
        if dry:
            # Keep the doorway address for the independent 6B comparisons.
            # Neither the door nor these surfaces establish a room type.
            if not (boxes or bombs or displays):
                if empty is None:
                    # The 24-draw pilot background also has a normalized
                    # projectile proof. Bind the full unnormalized stack here.
                    empty_stack = digest(canonical(draw_signatures(trace, draws)))
                prop_count = sum(g["type"] == 1 for g in obs["grid"])
                dry_room.check_empty_stack(empty_stack, doorway, walls, prop_count)
                additions.update(empty_stack=empty_stack, empty_props=prop_count)
            return {"floor": floor, "walls": walls, "shadows": shadows, "world": world,
                    "single_door": doorway, **additions}
        doors = inspect_doors(game, trace, draws, obs, uploads)
        if window is None:
            matched = inspect_open_doors(game, trace, draws, obs, uploads, doors)
        else:
            matched = inspect_window_doors(game, trace, draws, obs, uploads, doors, window)
        controls = ()
        if window is not None and boxes:
            _require(digest(canonical(world)) == window.world, "unverified shutter and projectile geometry")
            controls = tuple(primitive_id(s["draw"], s["first"], 2)
                             for s in (*shots["projectiles"], *shadows["shadows"]) if s["source"] != 1)
            _require(len(set(controls)) == len(controls) == 2 * len(boxes),
                     "incomplete shutter projectile controls")
        open_doors = _doors(matched, replay, offset=offset, window=window, shots=controls)
        appearance = inspect_tutorial_floor(game, trace, draws, obs, floor, materials)
        tutorial = start_room(game, appearance, evidence, replay.model_rgb, masks[1], floor_control=floor_control)
        if pure_stack is not None:
            _require(tutorial.get("room_type_id") == 1 and tutorial.get("status") == "candidate",
                     "unverified pure volley start room", "AL-ROOM-04")
        if bed:
            # FUN_006b8d50:106–135 swaps the sheet in room type 19 even
            # for subtype 10. Do not admit the isolated bed outside a proven
            # ordinary start room, or add a new room-task decline for it.
            _require(tutorial.get("room_type_id") == 1 and tutorial.get("status") == "candidate",
                     "unverified furniture room", "AL-ROOM-04")
        return {"floor": floor, "walls": walls, "shadows": shadows,
                "tutorial": tutorial, "open_doors": open_doors, "world": world, **additions}

    return prove

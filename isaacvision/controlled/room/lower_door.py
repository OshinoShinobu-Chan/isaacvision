"""Visible lower doorway and entrance inventory in two measured dry rooms.

This check has no authority over the room type, unseen geometry, enemies
or other detector lanes. Only the two observed lighting and wall stacks
are supported. Neither a room number nor a destination selects a label.
"""

import numpy as np

from isaacvision.dataset.replay import ReplayError

from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..replay.ownership import spans
from ..visual.animation_layers import inspect_layers
from ..visual.screen import check_geometry, check_layout
from . import door_edits
from .doors import inspect_doors
from .surface_evidence import geometry, measure_layers
from .walls import inspect_walls

_DOOR = "AL-ROOM-02"
_ENTRANCE = "AL-ROOM-03"
_SHEET = "gfx/grid/door_01_normaldoor.png"
_CROPS = [[64, 0, 128, 48], [0, 48, 64, 96], [64, 48, 128, 96], [0, 0, 64, 48]]
_SPAN = [[7, i, 2] for i in range(0, 8, 2)]
_BOX = (377, 418, 475, 480)
_MASK = "59e7cef2d84982db75568e7a8ef0faf5301f77cce19c31fd6fba700241da1c7c"
# The complete producer/consumer chain, followed by a separate source veto
# (all sprite tracks, positions and triangle ownership) and the graded RGB
# template on the joint door support. Identical boxes also occur when open.
_STACKS = {
    33: ("f0eb516abd773b59d13183ffa9c0226e62e140f5627414be47e8cf8a3541277b",
         "71790c7ef3fe202064d4ad2f2915ab5d5e05c97a16fba60931e23b50ea9d359f",
         "2cf32dbaccf6e6691ce3cc86f977350338e639e6bbe372721340388a58178e3a"),
    32: ("824c4c80b43a15299c182b300697fb37a50d2ea2550c0e178a8ebe45c10578f5",
         "415e653e79028b0958e7c3a3a111604b408ea1bbb68341fdfd588a71625440f7",
         "d863967c3c40465ea7ec29b594fb1b106c8c3c59cdaf31a720d212c5b75bbbf3"),
}
_SOURCE_FIELDS = ("source", "index", "type", "variant", "subtype", "sprite", "animation",
                  "animation_frame", "overlay_animation", "overlay_frame", "visible", "x", "y")
_PARTS = (
    # Background is completely masked by the shutters. Removing both
    # shutters also reveals their shared seam, invisible in either edit alone.
    ((0,), None, 0),
    ((1,), (427, 424, 451, 466), 708),
    ((2,), (401, 424, 425, 466), 708),
    ((3,), _BOX, 2984),
    ((1, 2), (401, 424, 451, 466), 1500),
    ((0, 1, 2, 3), _BOX, 4464),
)


def _require(condition, message, rule=_DOOR):
    if not condition:
        raise ReplayError(rule, message)


def _inventory(trace, snap, obs, materials, floor, uploads, lookup, expected):
    draws, groups = snap["draws"], snap["draw_groups"]
    try:
        stack = digest(canonical(draw_signatures(trace, draws)))
    except ValueError as exc:
        raise ReplayError("AL-ENU-01", "invalid single-door drawing sequence") from exc
    _require(stack == expected[0], "unsupported single-door composition", "AL-ENU-01")
    _require(snap.get("source_channels") == 2 and "protected_sources" not in obs
             and obs.get("has_water") is False and type(obs.get("players")) is int
             and obs["players"] == 1, "unverified single-door sources", _ENTRANCE)
    lists = []
    for name in ("grid", "entities"):
        entries = obs[name]
        _require(all(type(e.get("source")) is int for e in entries)
                 and len({e["source"] for e in entries}) == len(entries),
                 "invalid room source inventory", _ENTRANCE)
        lists.append([[e.get(k) for k in _SOURCE_FIELDS] for e in sorted(entries, key=lambda e: e["source"])])
    ranges = [[g["source"], spans(g)] for g in groups]
    _require(digest(canonical([lists, ranges])) == expected[1], "changed room sources or layers", _ENTRANCE)

    grade, shadow, player = check_layout(materials, floor)
    _require((grade, shadow, player) == (len(draws) - 12, 9, len(draws) - 14),
             "unsupported projection sequence", _ENTRANCE)
    check_geometry(trace, draws, grade, shadow, player)
    # The precomposed surfaces and HUD are bound above. Exhaust all other
    # world draws, including unmarked props, off-screen sprites and particles.
    # No trapdoor, ladder, hole, portal or light-beam layer can be skipped.
    paths = [materials["draws"][i][0]["paths"] for i in (5, 7, *range(10, player + 1))]
    _require(all(len(names) == 1 for names in paths), "ambiguous entrance materials", _ENTRANCE)
    names = [names[0] for names in paths]
    rocks = "gfx/grid/rocks_basement.png"
    poof = "gfx/effects/effect_009_poof01.png"
    if len(draws) == 33:
        creature = ["gfx/monsters/classic/monster_000_bodies01.png",
                    "gfx/monsters/classic/monster_024_frowninggaper.png"]
        middle = ["gfx/grid/grid_poop_2.png", "gfx/grid/grid_poop_1.png", rocks,
                  "gfx/grid/grid_poop_3.png", *creature, *creature, poof]
    else:
        horf = "gfx/monsters/classic/monster_029_horf.png"
        middle = [rocks, horf, poof, horf, "gfx/grid/effect_ember.png", poof,
                  "gfx/grid/grid_fireplace.png", "gfx/effects/effect_005_fire.png"]
    _require(names == ["gfx/grid/props_01_basement.png", _SHEET, *middle,
                       "gfx/characters/costumes/character_001_isaac.png"],
             "unsupported entrance or world layer", _ENTRANCE)
    layers = inspect_layers(lookup, trace, draws, groups, obs, uploads)
    _require(layers.keys() == {g["id"] for g in groups if g["source"] is not None}
             and all(item["status"] == "candidate" for item in layers.values()),
             "unresolved tagged room layer", _ENTRANCE)
    return player


def _contribution(replay, expected_rgb):
    ids = tuple(primitive_id(*r) for r in _SPAN)
    inventory = {p.id: p.replacements for g in replay.inventory for p in g.primitives}
    _require(inventory.get(ids[0]) == door_edits.KEYS[3] and all(inventory.get(k) == () for k in ids[1:]),
             "incomplete normal-door replacement inventory")
    for parts, box, count in _PARTS:
        native, mask = replay.ablate_primitives(*(ids[i] for i in parts))
        visible = geometry(native, mask)
        _require(visible["box_px"] == box and visible["changed_rgb"] == count
                 and visible["mask_sha256"] == visible["native_mask_sha256"],
                 "obscured door frame or shutters")
    _require(visible["mask_sha256"] == _MASK
             and visible == geometry(*replay.ablate("unresolved-7-0")),
             "door group differs from the joint primitive edit", "AL-RPL-02")
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    _require(digest(rgb[mask].tobytes()) == expected_rgb, "unverified door surface colors")
    # The two solid shutters identify one visual class. Closed:0, Break:0
    # and several opening/closing keys are all members of that class.
    _require(replay.matching_candidates(ids[0], "ordinary-door", lambda rgb: rgb) == ("door-1",)
             and replay.candidate_rgb(ids[0], "door-0") == replay.without_primitives_rgb(*ids[1:3]),
             "ambiguous normal-door pose or open comparison")
    return visible


def measure(game, trace, snap, obs, materials, floor, uploads, lookup, replay):
    """Prove the clipped or complete boundary, single door and lack of entrances."""
    draws = snap["draws"]
    expected = _STACKS[len(draws)]
    player = _inventory(trace, snap, obs, materials, floor, uploads, lookup, expected)
    doors = inspect_doors(game, trace, draws, obs, uploads)
    _require(doors["status"] == "matched" and not doors["unresolved_draws"]
             and len(doors["doors"]) == 1, "unexplained or missing door layer")
    item, = doors["doors"]
    observed, = obs["doors"]
    aliases = door_edits.pose_groups(game, 3)[1][1]
    _require(item["status"] == "matched" and item["ranges"] == _SPAN
             and [quad["crop"] for quad in item["quads"]] == _CROPS
             and all(quad["texture"] == _SHEET and quad["target"] == draws[4]["target"]
                     for quad in item["quads"])
             and observed.get("sprite") == "gfx/grid/Door_01_NormalDoor.anm2"
             and (observed.get("animation"), observed.get("animation_frame")) in aliases
             and item["slot"] == 3, "contradictory shutter, anchor or side")
    clipped = len(draws) == 32
    floor_px = (89, 0 if clipped else 58, 765, 422)
    boundary = inspect_walls(trace, draws, floor, materials)
    sides = ("left", "right", "down") if clipped else ("left", "right", "up", "down")
    _require(boundary["status"] == "candidate"
             and [(w["side"], w["draw"], w["first"]) for w in boundary["walls"]]
             == [(side, 6, 2 * i) for i, side in enumerate(sides)], "missing doorway support")
    walls = measure_layers(boundary, "walls", replay)
    _require(walls["status"] == "candidate" and walls["walls"][-1]["box"] == [89, 422, 765, 526]
             and geometry(*replay.ablate_primitives("d4-t0-n2"))["box_px"] == floor_px,
             "missing lower wall or measured floor")
    for group in snap["draw_groups"]:
        if any(i in (0, 5) or 10 <= i <= player for i, _, _ in spans(group)):
            _, mask = replay.ablate(group["id"])
            _require(not mask[418:480, 377:475].any(), "overlapping world object at door")
    return {"floor_px": floor_px, "contribution": _contribution(replay, expected[2])}

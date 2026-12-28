"""Measured start-room projectile volleys beside one independently proven effect.

Only a complete IVG1 draw signature selects a control. It binds the vertex
depths, tags, all producers and consumers, including the entire shadow pass.
Source matching, individual ablations and the two complementary clean photos
are still required before any detector or expert label can be produced.
"""

import re
from dataclasses import fields

from isaacvision.dataset.replay import ReplayError

from ..io import canonical, digest
from ..planning.room_binding import START_EXPECTED, check_template
from ..replay.ownership import recorded_groups, spans
from ..replay.validation import matches_json
from .effect_stacks import lookup, measurements

_EFFECT_RANGES = {"indicator": ((13, 0, 2),), "landing_shadows": ((12, 0, 4),), "creeps": ((5, 0, 2),)}


def find(trace, draws):
    """Look up a calibrated composition without consulting internal game state."""
    try:
        return lookup(trace, draws)
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        raise ReplayError("AL-SCR-01", "invalid effect volley stack or calibration") from exc


def check_materials(materials, expected):
    """Bind all material rows, including the light surface, to the measured control."""
    try:
        if (type(materials) is dict and type(materials.get("draws")) is list
                and digest(canonical(materials["draws"])) == expected):
            return
    except (TypeError, ValueError) as exc:
        raise ReplayError("AL-SCR-01", "invalid effect volley materials") from exc
    raise ReplayError("AL-SCR-01", "unverified effect volley materials")


def _recording(trace, snapshot):
    if type(snapshot) is not dict or type(snapshot.get("draws")) is not list:
        raise ReplayError("AL-SCR-01", "missing effect volley draws")
    return find(trace, snapshot["draws"])


def _same_calibration(candidate, recorded):
    # Concurrent first lookups can populate functools.cache independently.
    # Frozen records must agree in value and scalar type, even across reloads.
    return (recorded is not None and type(candidate) is type(recorded)
            and all(matches_json(getattr(candidate, f.name), getattr(recorded, f.name))
                    for f in fields(recorded)))


def match(trace, snapshot, materials):
    """Bind a candidate to its actual material inventory, including the light surface."""
    volley = _recording(trace, snapshot)
    if volley:
        check_materials(materials, volley.materials)
    return volley


def check_observation(trace, obs, *, variant, shots, sources):
    """Check the bound tick-8 observation and the complete initial and final inventories."""
    try:
        check_template({"scene": {"seed": 1234567, "stage": None, "room": None, "tick": 8,
                                  "expected": START_EXPECTED}}, obs)
        entities = obs["entities"]
        spawned = obs["spawned"]
        token = obs.get("bind_token")
        if (type(token) is not str or not re.fullmatch("[0-9a-f]{64}", token)
                or trace[:68] != b"IVG1" + token.encode("ascii") or obs.get("binding") != "egl-swap-mailbox-v1"
                or obs.get("paused") is not False or obs.get("player_dead") is not False
                or obs.get("hud_visible") is not True or "protected_sources" in obs
                or "volley_tick" in obs or "volley_count" in obs
                or obs.get("greedy") is not False or obs.get("has_water") is not False
                or not matches_json(obs.get("render_ordinal"), 2) or not matches_json(obs.get("players"), 1)
                or type(entities) is not list or len(entities) != shots + 2
                or type(spawned) is not list or len(spawned) != shots + 1
                or digest(canonical([entities, spawned])) != sources
                or not matches_json([e["source"] for e in entities], list(range(1, len(entities) + 1)))
                or not matches_json(entities[0]["type"], 1)):
            raise ValueError("inconsistent volley source inventory")
        for i, (actor, initial) in enumerate(zip(entities[1:], spawned, strict=True)):
            common = {"init_seed": 1234570 + i, "type": 9 if i else 1000, "variant": 0 if i else variant,
                      "subtype": 0, "visible": True, "vx": 0., "vy": 0., "overlay_animation": "", "overlay_frame": -1}
            if (not matches_json({k: actor.get(k) for k in common}, common)
                    or not matches_json(actor.get("frame"), 8)
                    or any(type(actor.get(k)) is not float for k in ("x", "y", "screen_x", "screen_y"))):
                raise ValueError("contradictory volley actor")
            before = {k: v for k, v in actor.items() if k != "source"}
            animation = ("", -1) if i else {29: ("Stomp", 0), 30: ("Idle", 0), 153: ("Idle", 0),
                                            22: ("Blood01", 0)}[variant]
            before.update(frame=0, animation=animation[0], animation_frame=animation[1])
            if not matches_json(initial, before):
                raise ValueError("changed effect volley spawn binding")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError("AL-ENU-01", "unverified effect volley sources") from exc


def _check_sources(volley, trace, snapshot, obs):
    check_observation(trace, obs, variant=volley.variant, shots=volley.shots, sources=volley.sources)
    try:
        if (not matches_json(snapshot.get("source_channels"), 2)
                or not matches_json(recorded_groups(trace, obs, snapshot), snapshot["draw_groups"])):
            raise ValueError("inconsistent volley primitive groups")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError("AL-ENU-01", "unverified effect volley sources") from exc


def partition(volley, trace, snapshot, obs, shots):
    """Produce the exact expected body partition for the full inventory check."""
    if not _same_calibration(volley, _recording(trace, snapshot)):
        raise ReplayError("AL-ENU-01", "unverified effect volley partition")
    _check_sources(volley, trace, snapshot, obs)
    if (type(shots) is not dict or shots.get("status") != "candidate"
            or type(shots.get("projectiles")) is not list or len(shots["projectiles"]) != volley.shots):
        raise ReplayError("AL-ENU-01", "unverified effect volley projectile atlas")
    result = {1: ((volley.layout[2], 0, 4),), 2: _EFFECT_RANGES[volley.lane]}
    tagged = {g["source"]: spans(g) for g in snapshot["draw_groups"] if g["source"] is not None}
    for i, tile in enumerate(shots["projectiles"]):
        if type(tile) is not dict or any(type(tile.get(k)) is not int for k in ("source", "draw", "first")):
            raise ReplayError("AL-ENU-01", "invalid effect volley projectile address")
        source = tile["source"]
        if (not 3 <= source <= volley.shots + 2 or source in result
                or tile["draw"] != volley.shot_draw or tile["first"] != 2 * i):
            raise ReplayError("AL-ENU-01", "displaced effect volley projectile")
        result[source] = ((tile["draw"], tile["first"], 2),)
    if result != tagged:
        raise ReplayError("AL-ENU-01", "crossed effect volley sources")
    return result


def controls(volley):
    """Every shot contributes one atlas quad and one leading persistent-shadow quad."""
    return tuple(f"d{draw}-t{2 * j}-n2" for draw in (volley.shot_draw, 0) for j in range(volley.shots))


def check_control(volley, lane, trace, snapshot, materials, obs, shots):
    """Recheck the exact calibration, address set and raw ownership before effect ablations."""
    if (not _same_calibration(volley, match(trace, snapshot, materials))
            or volley.lane != lane or type(shots) is not tuple or shots != controls(volley)):
        raise ReplayError("AL-ENU-01", "incomplete effect volley controls")
    _check_sources(volley, trace, snapshot, obs)


def check_geometry(lanes, components, *, volley=None):
    """Veto mismatched ordered boxes and masks on label and checked-view paths."""
    if type(lanes) is not dict or (components is not None and type(components) is not list):
        raise ReplayError("AL-ENU-01", "invalid effect volley geometry")
    try:
        checksum = digest(canonical([lanes, components] if components else lanes))
        # Each world digest is unique in the pinned table. Never trust the
        # caller's copy as the authority for the boxes it is trying to prove.
        measured = next((v for v in measurements().values() if v.world == checksum), None)
    except (TypeError, ValueError, OSError) as exc:
        raise ReplayError("AL-ENU-01", "invalid effect volley geometry") from exc
    if measured is None or (volley is not None and not _same_calibration(volley, measured)):
        raise ReplayError("AL-ENU-01", "unverified effect volley geometry")

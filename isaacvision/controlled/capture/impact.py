"""Small, closed set of native events used to scout difficult presentations.

These checks only establish that the requested experiment ran. Neither a
sprite name nor a difference between renders supplies a single-frame label.
"""

import numpy as np

from ..io import canonical, digest
from ..planning.room_binding import START_EXPECTED
from ..replay.materials import SPRITE_SHADER
from .graphics import records

NAMES = {
    1: "举书遮脸", 2: "巨型光束", 3: "全房爆破", 4: "玩家巨化", 5: "全屏像素化",
    6: "Host 伸展", 7: "Mega Maw 变形", 8: "超级乞丐合成前段", 9: "超级乞丐合成显形",
}
FROZEN = {8: 99, 9: 119}
CUTSCENE_RGB = {
    8: "640628d04d3d9c7d5d2b2dea0acf4c4b1503a8725af5da3eb46425162b0a5be8",
    9: "ee71b142fb6dd6a880be6d1e8ca03dbdbb8e679ccb7ccb80e9d4089bd433f0dc",
}
_ITEMS = {1: 33, 2: 441, 3: 483}
_ENEMIES = {6: (27, ("Shoot",)), 7: (262, ("FireRing", "Summon"))}
_TICKS = {1: (12,), 2: (6, 18), 3: (3, 4), 4: (10, 12), 5: (28,),
          6: (43, 50, 56), 7: (56, 58, 60), 8: (0,), 9: (0,)}
_OTHER_CONTROLS = {"overlay", "door_setup", "view_index", "view_count", "volley_tick", "volley_count"}


def check_request(scene, event):
    """Restrict each action to measured positions in an isolated single room."""
    expected = scene["expected"]
    if (scene["commands"] != [f"impact {event}"] or scene["tick"] not in _TICKS[event]
            or scene["seed"] > 2**31 - 132):
        raise ValueError("impact requires one isolated event at a supported phase")
    if scene["room"] is None:
        if scene["stage"] is not None or expected != START_EXPECTED or scene["seed"] != 1234567:
            raise ValueError("impact requires the measured fresh start")
    elif (event in FROZEN or not scene["stage"] or not expected
          or expected["shape"] != 1 or expected["type"] != 1 or "config_stage_id" not in expected):
        raise ValueError("unsupported impact destination")


def _actor(obs, kind, variant):
    entities = obs.get("entities")
    if (type(entities) is not list or not 1 <= len(entities) <= 4096
            or any(type(e) is not dict or not {"type", "variant"} <= e.keys() for e in entities)):
        raise ValueError("invalid impact actor inventory")
    matches = [e for e in entities if e["type"] == kind and e["variant"] == variant]
    if (len(matches) != 1 or any(type(matches[0].get(k)) is not int for k in ("type", "variant", "subtype"))
            or matches[0]["subtype"] != 0):
        raise ValueError("missing or ambiguous impact actor")
    return matches[0]


def _setup(obs, event):
    """Require the same isolated player, room and loadout throughout the scan."""
    tick = obs.get("tick")
    hud = obs.get("hud")
    start = obs.get("room_index") == 0x54
    fixed = {"players": 1, "curses": 0, "shape": 1, "type": 1, "room_index": 0x54 if start else -3}
    if start:
        fixed.update(START_EXPECTED, seed=1234567)
    if (_OTHER_CONTROLS.intersection(obs) or obs.get("spawned") != []
            or obs.get("greedy") is not False or (event in FROZEN and not start)
            or any(type(obs.get(k)) is not int or obs[k] != value for k, value in fixed.items())
            or any(type(obs.get(k)) is not int for k in ("seed", "frame", "room_frame"))
            or not 1 <= obs["seed"] <= 2**31 - 132
            or type(tick) is not int or obs["frame"] != 75 + tick
            or obs["room_frame"] != (75 if start else 15) + tick
            or any(obs.get(k) is not True for k in ("hud_visible", "controls_enabled", "accepts_controls"))
            or obs.get("player_dead") is not False):
        raise ValueError("unconfirmed impact event or presentation")
    expected = {"character": 0, "coins": 0, "keys": 0, "bombs": 1, "trinkets": [0, 0],
                "pockets": [{"card": 0, "pill": 0}] * 4}
    if type(hud) is not dict or canonical({k: hud.get(k) for k in expected}) != canonical(expected):
        raise ValueError("unexpected impact HUD")
    slots = hud.get("active")
    if (type(slots) is not list or len(slots) != 4
            or any(type(s) is not dict or type(s.get("item")) is not int
                   or s["item"] != (_ITEMS.get(event, 0) if i == 0 else 0)
                   for i, s in enumerate(slots))):
        raise ValueError("unconfirmed active item")
    player = _actor(obs, 1, 0)
    if player.get("visible") is not True or type(player.get("init_seed")) is not int:
        raise ValueError("missing impact player")
    return player


def check_observation(obs, event):
    """Reject mixed controls, false starts, other poses and stale readbacks."""
    if event is None:
        if "impact" in obs:
            raise ValueError("unexpected impact event")
        return
    if type(event) is not int or event not in NAMES:
        raise ValueError("unknown impact event")
    frozen = event in FROZEN
    if (type(obs.get("impact")) is not int or obs["impact"] != event
            or obs.get("tick") not in _TICKS[event] or obs.get("paused") is not frozen
            or type(obs.get("render_ordinal")) is not int or obs["render_ordinal"] != FROZEN.get(event, 2)):
        raise ValueError("unconfirmed impact event or presentation")
    player = _setup(obs, event)
    if event in (1, 3, 4) and player.get("animation") != "PickupWalkDown":
        raise ValueError("missing raised item pose")
    if event == 2:
        beam = _actor(obs, 7, 6)
        if beam.get("animation") != "LargeRedLaser" or beam.get("visible") is not True:
            raise ValueError("missing giant beam")
    if event in _ENEMIES:
        kind, poses = _ENEMIES[event]
        enemy = _actor(obs, kind, 0)
        if (type(enemy.get("init_seed")) is not int or enemy["init_seed"] != obs["seed"] + 3
                or enemy.get("visible") is not True or enemy.get("animation") not in poses):
            raise ValueError("missing enemy transformation")
    if frozen:
        if _actor(obs, 3, 102).get("visible") is not False:
            raise ValueError("unconfirmed frozen familiar cutscene")
        if any(_actor(obs, 3, v).get("visible") is not True for v in (24, 64)):
            raise ValueError("missing initial familiars")


def baseline(event, obs):
    """Use the last pre-trigger render, or the same enemy at rest after spawning."""
    tick = obs["tick"]
    active = tick >= 0
    if (("impact" in obs) != active
            or active and (type(obs["impact"]) is not int or obs["impact"] != event)
            or obs.get("paused") is not (active and event in FROZEN)):
        raise ValueError("impact window changed trigger or pause state")
    _setup(obs, event)
    if event not in _ENEMIES:
        return tick == -1 and obs["render_ordinal"] == 2
    if tick < 20 or obs["render_ordinal"] != 2:
        return False
    enemy = _actor(obs, _ENEMIES[event][0], 0)
    if type(enemy.get("init_seed")) is not int or enemy["init_seed"] != obs["seed"] + 3:
        raise ValueError("impact window lost enemy identity")
    return enemy.get("animation") == "Idle" and enemy.get("visible") is True


def _region(frame, obs, kind, radius):
    actor = _actor(obs, kind, 0)
    point = actor.get("screen_x"), actor.get("screen_y")
    if actor.get("visible") is not True or any(type(v) not in (int, float) or not 0 <= v <= 427 for v in point):
        raise ValueError("missing impact screen position")
    x, y = (round(v * 2) for v in point)
    if not (radius <= x <= 854 - radius and 2 * radius <= y <= 468):
        raise ValueError("clipped impact comparison")
    return frame[y-2*radius:y+12, x-radius:x+radius]


def _detail(region):
    return sum(int(np.any(np.diff(region, axis=axis) != 0, axis=2).sum()) for axis in (0, 1))


def _check_reference_pixels(obs, before):
    """The unshaken reference must show the original counters and player detail."""
    image = np.frombuffer(before, np.uint8).reshape(480, 854, 3)
    white = np.all(image[92:164, 66:104] == 255, axis=2)
    if (digest(white.tobytes()) != "3cbb1bb93d0e007fe20c2ac4b90940f1945c61d315a9d900a9befdbca3423439"
            or _detail(_region(image, obs, 1, 36)) < 500):
        raise ValueError("missing impact reference HUD or player detail")


def check_change(event, reference, obs, rgb):
    """Reject weak changes in the measured native 854×480 setups before sealing.

    Local comparisons follow the actor, subtract the median per-channel shift
    and require changes in the upper silhouette as well as the whole region.
    These thresholds scout poses only. They are not visibility or label rules.
    """
    if reference is None:
        raise ValueError("missing stable impact reference")
    origin, before = reference
    keys = ("seed", "room_index", "variant", "subtype", "config_stage_id", "room_config")
    if (not baseline(event, origin) or before == rgb
            or any(canonical(origin.get(k)) != canonical(obs.get(k)) for k in keys)
            or _actor(origin, 1, 0)["init_seed"] != _actor(obs, 1, 0).get("init_seed")):
        raise ValueError("invalid or identical impact reference")
    _check_reference_pixels(origin, before)
    if event in FROZEN:
        if digest(rgb) != CUTSCENE_RGB[event]:
            raise ValueError("unknown cutscene image")
        return
    prior, current = (np.frombuffer(raw, np.uint8).reshape(480, 854, 3).astype(np.int16)
                      for raw in (before, rgb))
    if event == 2:
        # This setup always fires vertically down the middle. Exclude a red
        # flash, a horizontal strip and isolated red particles elsewhere.
        red = current[:, :, 0] - current[:, :, 1:].max(axis=2)
        beam = (red > 100) & (current[:, :, 0] - prior[:, :, 0] > 80)
        strong = (beam.sum() >= 30_000 and (beam[:, 330:520].sum(axis=1) >= 80).sum() >= 180
                  and beam[:, :200].sum() + beam[:, 650:].sum() < 10_000)
    elif event == 3:
        changed = current - prior
        # Whole-room distortion with a bright core; uniform flashes fail.
        rise = changed.max(axis=2)
        strong = ((rise > 80).sum() >= 100_000 and (rise < 40).sum() >= 30_000
                  and (current.min(axis=2) > 175).sum() >= 20_000
                  and (current.max(axis=2) < 150).sum() >= 30_000
                  and (np.ptp(changed, axis=2) > 35).sum() >= 30_000)
    else:
        kind = _ENEMIES[event][0] if event in _ENEMIES else 1
        radius = {5: 37, 6: 45, 7: 100}.get(event, 64)
        a, b = _region(prior, origin, kind, radius), _region(current, obs, kind, radius)
        delta = b - a
        delta -= np.median(delta, axis=(0, 1)).astype(np.int16)
        changed = np.abs(delta).max(axis=2) > 45
        if event == 5:
            strong = changed.sum() >= 500 and 0 < _detail(b) * 5 <= _detail(a) * 4
        else:
            minimum, upper = {1: (2000, 350), 4: (3600, 1200), 6: (2500, 850), 7: (8500, 1400)}[event]
            strong = changed.sum() >= minimum and changed[:radius].sum() >= upper
    if not strong:
        raise ValueError("insufficient visual impact")


def check_effect(obs, trace, draws, rgb_sha256):
    """Confirm the paused image or a native effect with no inventory readback.

    Using the card directly leaves the pocket slots empty. Check its actual
    card-front UVs; for pixelation require the player sprite shader input.
    Neither check substitutes for the visual-change filter or a task label.
    """
    event = obs.get("impact")
    if event in FROZEN and rgb_sha256 != CUTSCENE_RGB[event]:
        raise ValueError("wrong frozen impact image")
    if event not in (4, 5):
        return
    upload = ("8746326109ba911fb5fb8859219af9848f0a893a5465619a19e008e248396abc" if event == 4 else
              "ac4a71ddc8128bebf915d365e480632f57a8c6a4032d585ea92434de12b15eec")
    targets = {i for i, draw in enumerate(draws)
               if draw["samplers"].get("0", {}).get("rgba_sha256") == upload}
    if len(targets) != 1:
        raise ValueError("missing or ambiguous impact effect")
    index, programs = -1, {}
    for kind, data in records(trace):
        if kind == "program":
            pid, shaders, attrs = data
            if tuple(digest(src) for _, src in shaders) == SPRITE_SHADER:
                programs[pid] = {name: slot for slot, name in attrs}
        elif kind == "draw":
            index += 1
            if index not in targets:
                continue
            pid, count, arrays = data
            slots = programs.get(pid, {})
            if event == 4:
                uv = arrays.get(slots.get(b"TexCoord"))
                if (count == 6 and uv and uv[:3] == (2, 0x1406, 0) and digest(uv[3]) ==
                        "ef1df69194171f16243af09b6820069dff38c166796fff1c496a0cfda8c468da"):
                    return
            elif count == 12 and arrays.get(slots.get(b"PixelationAmount")) == (
                    1, 0x1406, 0, b"\x00\x00\x80\x3f" * count):
                return
            break
    raise ValueError("unconfirmed card or pixelation draw")

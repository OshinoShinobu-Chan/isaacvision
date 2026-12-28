"""Verify the isolated bomb presentations measured on Linux v1.7.9b.

The calibration table comes from independent four- and six-instance captures
of bomb-window-v24. Its keys bind all 26 or 27 IVG1 draws, including shadow, light,
foreground, HUD and final copy. No capture UID, requested phase or screenshot
hash selects a composition. Observations can veto it. Every layer and the
complete source are remeasured. Only the body supplies a detector box.
"""

from dataclasses import dataclass
from functools import cache
from math import isfinite
from struct import error as StructError
from struct import pack, unpack_from
from types import MappingProxyType

import numpy as np

from isaacvision.dataset.coverage import WORLD_LANES
from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH, tight_box

from .. import CONFIG
from ..capture.graphics import records
from ..io import canonical, decode, digest, read
from ..replay.draw_templates import draw_signatures
from ..replay.materials import SPRITE_SHADER, rectangles
from ..replay.validation import matches_json

_TABLE = CONFIG / "bomb-geometry.jsonl"
_SHA = "a80e68bb0841787125334163d72bbf3f65504af51a2b16d7993babce804fdaaf"
_RULE = "AL-SCR-01"
_GEOMETRY = "AL-RPL-03"
_JOINT = "AL-RPL-02"
_MARKER = (4, 0x1406, 0, pack("<4f", 137.125, 2., .625, 0.) * 6)
_ORIGIN = ("variant", "animation_frame", "frame", "screen_x", "screen_y", "vx", "vy")
_BOMB = "gfx/items/pick ups/pickup_016_bomb.png"
_HOT = "gfx/bosses/afterbirth/littlehorn_orange.png"
_GOLD = "gfx/items/pick ups/pickup_016_bomb2.png"
_SPARK = ("gfx/characters/costumes/n_forgotten_bomb_sparks.png",
          "gfx/items/pick ups/bomb_spark.png", "gfx/items/pick ups/bombs/costumes/bomb_spark.png")
_UPLOADS = {
    _BOMB: (256, 256, "1b5ed80aeb7b56cf95534cd4a9da919a2131058e6405fd99cd2d04473c9f27ac"),
    _HOT: (512, 256, "a72d934dc889ff535cd71b27ac24b88cd128afeb2710daadd1d1a2e7b5e19ae8"),
    _GOLD: (256, 256, "c295aa80c0d1c20e4f40ef56caad83bba526b9fa5513e156708c5118e1ee3473"),
    _SPARK: (128, 64, "a3d9b3f2e5d72d625be477dc5b17ca7679dbc2164796a41ef06a1feecb531bba"),
}
# FUN_00432ed0, FUN_00408be0: layer count covers all ANM2 definitions.
# The extra Hole tracks have no frame in the measured Appear poses.
_TRACKS = {
    0: ("gfx/004.000_Bomb.anm2", "Pulse", 2, _BOMB),
    3: ("gfx/004.003_Troll Bomb.anm2", "Appear", 3, _BOMB),
    4: ("gfx/004.004_Megatroll Bomb.anm2", "Appear", 3, _BOMB),
    8: ("gfx/004.008_Hot Troll Bomb.anm2", "Appear", 4, _HOT),
    18: ("gfx/004.018_Golden Troll Bomb.anm2", "Appear", 3, _GOLD),
}


@dataclass(frozen=True, slots=True)
class _Proof:
    box: tuple[int, ...]
    pixels: int
    mask: str
    rgb: str


@dataclass(frozen=True, slots=True)
class _Body:
    origin: tuple
    shadow: tuple[int, ...]
    body_xy: tuple[int, ...]
    body_uv: tuple[int, ...]
    body: _Proof

    @property
    def ranges(self):
        return ((11, 0, 2),)


@dataclass(frozen=True, slots=True)
class _Stack(_Body):
    spark_xy: tuple[int, ...]
    spark_uv: tuple[int, ...]
    spark: _Proof
    joint: _Proof

    @property
    def ranges(self):
        return ((11, 0, 2), (12, 0, 2))


# The only measured single-layer cases with a nonempty contribution.
# The ANM2 Appear:5/6 track uses this exact UV and no secondary layer.
# Both were independently reproduced with IVG1 in bomb-window-v25.
_SINGLE = MappingProxyType({
    "23bef3faa28f27e3594ece4af6564f13d2af65a251e70097e9615f781c2e4d4d": _Body(
        (8, 5, 5, 148.50001525879, 94., 0., 0.), (138, 90, 159, 98), (287, 33, 307, 206),
        (16, 176, 64, 224), _Proof((292, 76, 302, 199), 786,
                                   "a4cf0a99fb96ad70a22cd4e627f461323b8b55a4d5095017a46d9ace8f1a6150",
                                   "241b898a39a9c57dfae637036db4cc3fd191ad41a6bf19a653e9313d5bd4525f")),
    "91346effb22cc7867e7e2c99afee0ad453f6bb0e542913b49b548436f7336e9b": _Body(
        (8, 6, 6, 148.50001525879, 94., 0., 0.), (138, 90, 159, 98), (287, 25, 311, 207),
        (16, 176, 64, 224), _Proof((292, 70, 305, 199), 968,
                                   "aa4a525ceadd1e0f9e793b4ffa4861c32229b762ab34215f1b74aede68d1e69f",
                                   "5bde62174a633c8037b9d955c0a7bbc46f7e24a0be705ad0885d11cc1c349a0a")),
})

# In three squashed Appear poses the whole persistent projection lies behind
# opaque body pixels. The calibration is for the exposed shadow after erasing
# the body, and the same pixels with both primitives removed, respectively.
_COVERED = MappingProxyType({
    "ca5555c5ca4c9578b50b576437c3220acdc18632c8bb3c8feb8c00cc5ac27f9e": (
        544, "b9f9ca3cd07425d8038a6d1a919f4e47c2f0f3f9c95dc20e19a08e7ed85d69bd",
        "6b20be696272020d1c26f07bd741323bd2e397b3b9bce7beadd226fe37f287ae",
        "25658cdc1574ceaa19f77594cbef5babc540259707d6fe94121cb2f38f9e91a9"),
    "5423bb0991dbccc2da39ee90057da80010eca097ffe5a346de1069d5173425f3": (
        596, "874e0d780519896067dd405784e36a8273e773babc82bfe61d43b1b492dc2d43",
        "f9532ad4530f01a2b386754108a7b78290df91d5bc9a64c3250bb48e1e1e8cb6",
        "4c0d9f09f8d2176f26964649aa47eef13f1d33260bbf037f7dc684f5effd937d"),
    "fcf96e9c173389f052eee955cbc0d672303bfa10e756055dacf71c881dfded56": (
        544, "8ec0abe8b3fb7c3012838c2992b3eb5adb04dae98df34864f275d6d249c09a4d",
        "63b5c878abda6a7fd71157e58b8805eff43a24f301e0df0943c46c0611fa24be",
        "77a6c36ab0d7bcb8efe70da50e79c9f227ae5138fba7fb791ceb18c97db3f39f"),
})


def _require(ok, message, rule=_RULE):
    if not ok:
        raise ReplayError(rule, message)


def _proof(box, pixels, mask, rgb):
    return _Proof(tuple(box), pixels, mask, rgb)


@cache
def _calibration():
    """Load only the installed table pinned by the reviewed rules."""
    raw = read(_TABLE, 128 << 10)
    _require(digest(raw) == _SHA, "changed isolated bomb geometry", "AL-SYS-02")
    stacks = {}
    shadows = {s.origin: s.shadow for s in _SINGLE.values()}
    for line in raw.splitlines():
        row = decode(line)
        origin, key = tuple(row["origin"]), row["signature"]
        stack = _Stack(origin, tuple(row["shadow"]), *map(tuple, row["body_quad"]), _proof(*row["body"]),
                       *map(tuple, row["spark_quad"]), _proof(*row["spark"]), _proof(*row["joint"]))
        _require(key not in stacks and origin not in shadows and origin[0] in _TRACKS
                 and stack.body.pixels + stack.spark.pixels == stack.joint.pixels,
                 "inconsistent isolated bomb calibration", "AL-SYS-02")
        stacks[key] = stack
        shadows[origin] = stack.shadow
    boxes = frozenset(stack.body.box for stack in stacks.values())
    _require(len(stacks) == 113 and len(boxes) == 94, "incomplete isolated bomb calibration", "AL-SYS-02")
    return MappingProxyType(stacks), MappingProxyType(shadows), boxes.union(s.body.box for s in _SINGLE.values())


def measured_stack(signatures):
    """Bind every lighting producer and transfer to the exact measured layers."""
    table = _SINGLE if len(signatures) == 26 else _calibration()[0]
    return table.get(digest(canonical(signatures)))


def single_material(draws):
    """Identify the upload requiring the special one-layer lighting check."""
    return (len(draws) == 26
            and draws[11]["samplers"].get("0", {}).get("rgba_sha256") == _UPLOADS[_HOT][2])


def body_boxes():
    """Return the set of measured final body envelopes, excluding sparks and halo."""
    return _calibration()[2]


def body_stacks():
    """Yield each complete draw signature with its measured body, retaining box collisions."""
    yield from _calibration()[0].items()
    yield from _SINGLE.items()


def isolated_geometry(lanes) -> bool:
    """Check the complete B geometry of an already measured two-actor scene."""
    if (type(lanes) is not dict or lanes.keys() != set(WORLD_LANES)
            or lanes["player"] != [(399, 308, 455, 374)]
            or type(lanes["bomb"]) is not list or len(lanes["bomb"]) != 1
            or any(items != [] for lane, items in lanes.items() if lane not in ("bomb", "player"))):
        return False
    box = lanes["bomb"][0]
    return (type(box) is tuple and all(type(x) is int for x in (*box, *lanes["player"][0]))
            and box in body_boxes())


def pose_origin(entity):
    """Read a measured track and its seven pose coordinates for consistency checks."""
    values = tuple(entity.get(k) for k in _ORIGIN)
    if (any(type(v) is not int for v in values[:3]) or values[0] not in _TRACKS
            or any(type(v) not in (int, float) or not isfinite(v) for v in values[3:])):
        return None
    sprite, animation, layers, _ = _TRACKS[values[0]]
    if (entity.get("sprite") != sprite or entity.get("animation") != animation
            or type(entity.get("layers")) is not int or entity["layers"] != layers):
        return None
    return values


def shadow_projection(entity):
    """Return the measured logical shadow rectangle for the observed pose, if any.

    The shadow inspector independently checks the actual quad and its composite.
    A shadow alone cannot identify a body or establish an animation state.
    """
    return _calibration()[1].get(pose_origin(entity))


def _upload(*paths):
    return [{"kind": "upload", "paths": list(paths), "unit": "0"}]


def _surface(kind):
    return [{"kind": kind, "paths": [], "unit": "0"}]


def _transfer(producer):
    return [{"kind": "render_target", "paths": [], "unit": "0", "generation": 1, "last_draw": producer}]


_HEAD = [
    _upload("gfx/shadow.png"), [{"kind": "solid", "paths": []}],
    _upload("gfx/overlays/basement/1x1_overlay_4.png"), _upload("gfx/backdrop/light_gradient.png"),
    _surface("floor_surface"), _surface("wall_surface_candidate"),
    _upload("gfx/grid/door_04_selfsacrificeroomdoor.png"), _upload("gfx/grid/door_02_treasureroomdoor.png"),
    _upload("gfx/grid/door_01_normaldoor.png"), _upload("gfx/backdrop/shading.png"), _transfer(0),
]
_TAIL = [
    _upload("gfx/characters/costumes/character_001_isaac.png"), _transfer(3), _transfer(14),
    _upload("gfx/ui/minimap1.png"), _surface("minimap_surface_candidate"),
    *([_upload("gfx/ui/hudpickups.png"), _upload("font/pftempestasevencondensed_0.png")] * 3),
    _upload("gfx/ui/hudpickups.png"), _upload("gfx/ui/ui_hearts.png"), _transfer(25),
]
_RANGES = [{"draw": n, "first": 0, "count": 2, "shaders": list(SPRITE_SHADER)} for n in (11, 12)]
_SINGLE_TAIL = [*_TAIL[:2], _transfer(13), *_TAIL[3:-1], _transfer(24)]


def absence_materials(rows, *, transparent):
    """Check the entire material list for a transparent tile or no sprite draw."""
    if transparent:
        return matches_json(rows, [*_HEAD, _upload(_BOMB), *_SINGLE_TAIL])
    return matches_json(rows, [*_HEAD, *_TAIL[:2], _transfer(12), *_TAIL[3:-1], _transfer(23)])


def _owners(groups, stack):
    _require(type(groups) is list and groups, "missing bomb draw groups")
    claimed = {n for n, _, _ in stack.ranges}
    found = False
    for group in groups:
        _require(type(group) is dict and type(group.get("ranges")) is list, "invalid bomb draw group")
        if group.get("id") == "entity-2":
            _require(not found and type(group.get("source")) is int and group["source"] == 2
                     and matches_json(group["ranges"], _RANGES[:len(claimed)]), "unverified entity-2 ranges")
            found = True
        else:
            _require(group.get("source") != 2 and all(
                type(span) is dict and span.get("draw") not in claimed for span in group["ranges"]),
                "overlapping entity-2 range")
    _require(found, "missing entity-2 group")


def _quads(trace, draws, stack, body):
    """Independently verify source markers, current samplers and both vertex arrays."""
    expected = {11: (body, stack.body_xy, stack.body_uv)}
    if type(stack) is _Stack:
        expected[12] = (_SPARK, stack.spark_xy, stack.spark_uv)
    _verify_quads(trace, draws, expected)


def transparent_quad(trace, draws, xy, uv):
    """Verify a tagged blank tile on the measured, nonempty bomb sheet."""
    raw = _verify_quads(trace, draws, {11: (_BOMB, xy, uv)})
    width, height, _ = _UPLOADS[_BOMB]
    left, top, right, bottom = uv
    pixels = np.frombuffer(raw, np.uint8).reshape(height, width, 4)
    _require(0 <= left < right <= width and 0 <= top < bottom <= height
             and pixels[:, :, 3].any() and not pixels[top:bottom, left:right].any(),
             "unverified transparent bomb texels", "AL-ENU-01")
    return _BOMB


def _verify_quads(trace, draws, expected):
    """Return the body upload only after verifying every draw in the source."""
    programs, textures, units = {}, {}, {}
    body_upload = None
    n = 0
    for kind, data in records(trace):
        if kind == "program":
            pid, stages, attributes = data
            slots = {name: slot for slot, name in attributes}
            _require(pid not in programs and len(slots) == len(dict(attributes)) == len(attributes),
                     "ambiguous bomb program")
            programs[pid] = tuple(digest(raw) for _, raw in stages), slots
        elif kind == "texture":
            texture, width, height, *_, raw = data
            _require(texture not in textures, "redefined texture")
            textures[texture] = width, height, raw
        elif kind == "state":
            units = {}
        elif kind == "uniform" and data[1] == 0x8B5E:
            unit, texture = unpack_from("<II", data[3])
            _require(unit not in units, "ambiguous sampler")
            units[unit] = texture
        elif kind == "draw":
            if n in expected:
                path, xy, uv = expected[n]
                width, height, sha = _UPLOADS[path]
                draw = draws[n]
                pid, count, arrays = data
                shaders, slots = programs[pid]
                _require(count == 6 and pid == draw["program"] and shaders == SPRITE_SHADER
                         and type(draw["triangles"]) is int and draw["triangles"] == 2
                         and units.keys() == {0}, "unverified bomb quad")
                texture = units[0]
                w, h, raw = textures[texture]
                sampler = {"texture": texture, "width": width, "height": height, "rgba_sha256": sha}
                _require(raw is not None and (w, h, digest(raw)) == (width, height, sha)
                         and canonical(draw["samplers"]) == canonical({"0": sampler}),
                         "unverified bomb upload")
                _require(arrays[slots[b"ColorizeIn"]] == _MARKER, "unverified entity-2 source marker")
                _require(rectangles(arrays[slots[b"Position"]], 3, (2, 2)) == [xy]
                         and rectangles(arrays[slots[b"TexCoord"]], 2, (width, height)) == [uv],
                         "displaced bomb quad or UV")
                if n == 11:
                    body_upload = raw
            n += 1
    _require(n == 25 + len(expected) and all(
        draws[i]["program"] == draws[11]["program"] and draws[i]["target"] == draws[4]["target"]
        for i in expected), "unexpected bomb layer target")
    return body_upload


def match_single(trace, snapshot, materials):
    """Check a body without sparks. Transparent quads or light alone never match."""
    _require(type(trace) is bytes and type(snapshot) is dict and type(materials) is dict,
             "invalid single bomb inputs")
    draws, rows = snapshot.get("draws"), materials.get("draws")
    candidate = type(rows) is list and len(rows) == 26 and rows[11] == _upload(_HOT)
    if type(draws) is not list or len(draws) != 26:
        _require(not candidate, "incomplete single bomb presentation")
        return None
    try:
        if not single_material(draws) and not candidate:
            return None
        stack = measured_stack(draw_signatures(trace, draws))
        _require(type(stack) is _Body and matches_json(rows, [*_HEAD, _upload(_HOT), *_SINGLE_TAIL]),
                 "unverified single bomb presentation")
        _owners(snapshot.get("draw_groups"), stack)
        _quads(trace, draws, stack, _HOT)
    except ReplayError:
        raise
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, StructError) as exc:
        raise ReplayError(_RULE, "invalid single bomb evidence") from exc
    return stack


def _paired_layers(rows, groups):
    if not (type(rows) is list and len(rows) == 27 and rows[:11] == _HEAD and rows[13:] == _TAIL):
        return False
    if rows[12] == _upload(*_SPARK) or rows[11] in (_upload(_BOMB), _upload(_HOT), _upload(_GOLD)):
        return True
    for group in groups:
        if type(group) is dict and group.get("source") == 2:
            spans = group.get("ranges")
            if type(spans) is list and [(r["draw"], r["first"], r["count"]) for r in spans] == [
                    (11, 0, 2), (12, 0, 2)]:
                return True
    return False


def match(trace, snapshot, materials):
    """Recognize a measured 27-draw composition, rejecting unverified lookalikes."""
    _require(type(trace) is bytes and type(snapshot) is dict and type(materials) is dict,
             "invalid bomb-phases inputs")
    draws, rows = snapshot.get("draws"), materials.get("draws")
    try:
        stack = (measured_stack(draw_signatures(trace, draws))
                 if type(draws) is list and len(draws) == 27 else None)
        if stack is None:
            if _paired_layers(rows, snapshot.get("draw_groups", ())):
                raise ReplayError(_RULE, "unsupported bomb-phases presentation")
            return None
        body = _TRACKS[stack.origin[0]][3]
        expected = [*_HEAD, _upload(body), _upload(*_SPARK), *_TAIL]
        _require(matches_json(rows, expected), "unverified bomb-phases materials")
        _owners(snapshot.get("draw_groups"), stack)
        _quads(trace, draws, stack, body)
    except ReplayError:
        raise
    except (ValueError, TypeError, IndexError, KeyError, StructError) as exc:
        raise ReplayError(_RULE, "invalid bomb-phases evidence") from exc
    return stack


def _bomb_entity(stack, obs):
    entities = obs.get("entities") if type(obs) is dict else None
    _require(type(entities) is list and len(entities) == 2 and all(
        type(e) is dict and type(e.get("type")) is int and type(e.get("source")) is int
        for e in entities) and {e["source"]: e["type"] for e in entities} == {1: 1, 2: 4},
        "unexpected bomb entity inventory")
    entity = next(e for e in entities if e["source"] == 2)
    _require(pose_origin(entity) == stack.origin and entity.get("visible") is True
             and type(entity.get("subtype")) is int and entity["subtype"] == 0
             and entity.get("overlay_animation") == "" and type(entity.get("overlay_frame")) is int
             and entity["overlay_frame"] == -1, "conflicting bomb sprite, position or overlay")


def _ablation(result):
    _require(type(result) is tuple and len(result) == 2 and all(
        type(m) is np.ndarray and m.dtype == np.bool_ and m.shape == (FRAME_HEIGHT, FRAME_WIDTH)
        for m in result), "invalid bomb contribution mask", _GEOMETRY)
    return result


def _check_proof(name, pair, proof, rgb, projection):
    native, mask = pair
    _require(np.array_equal(native, mask), f"{name} native and model masks differ", _GEOMETRY)
    _require(int(mask.sum()) == proof.pixels > 0, f"{name} contribution size differs", _GEOMETRY)
    x, y, r, b = projection
    _require(0 <= x < r <= FRAME_WIDTH and 0 <= y < b <= FRAME_HEIGHT
             and mask[y:b, x:r].sum() == proof.pixels, f"{name} mask outside projection", _GEOMETRY)
    _require(digest(mask.tobytes()) == proof.mask, f"{name} final visible mask differs", _GEOMETRY)
    _require(digest(rgb[mask].tobytes()) == proof.rgb, f"{name} masked RGB differs", _GEOMETRY)
    _require(tight_box(mask) == proof.box, f"{name} box differs", _GEOMETRY)


def covered_shadow(trace, draws, obs, item, replay):
    """Count the verified hidden pixels, never a visible box or landing shadow."""
    if len(draws) != 27 or (item["draw"], item["first"], item["source"]) != (0, 0, 2):
        return 0
    signature = digest(canonical(draw_signatures(trace, draws)))
    if signature not in _COVERED:
        return 0
    stack = _calibration()[0][signature]
    _bomb_entity(stack, obs)
    _require(item["box"] == [2 * x for x in stack.shadow], "misplaced covered shadow", _GEOMETRY)
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)
    exposed, background = (
        np.frombuffer(replay.without_primitives_rgb(*ids), np.uint8).reshape(rgb.shape)
        for ids in (("d11-t0-n2",), ("d0-t0-n2", "d11-t0-n2")))
    body = np.any(exposed != rgb, axis=2)
    _check_proof("covering body", (body, body), stack.body, rgb, stack.body_xy)
    mask = np.any(exposed != background, axis=2)
    actual = (int(mask.sum()), digest(mask.tobytes()), digest(exposed[mask].tobytes()),
              digest(background[mask].tobytes()))
    _require(actual == _COVERED[signature] and tight_box(mask) == tuple(item["box"])
             and body[mask].all(), "unverified body and shadow occlusion", _JOINT)
    return actual[0]


def measure(stack, obs, replay):
    """Return the visible body box after accounting for every source layer."""
    _require(type(stack) in (_Body, _Stack), "unverified bomb-phases stack")
    _bomb_entity(stack, obs)
    raw = getattr(replay, "model_rgb", None)
    _require(type(raw) is bytes and len(raw) == FRAME_WIDTH * FRAME_HEIGHT * 3,
             "missing or invalid model RGB", _GEOMETRY)
    rgb = np.frombuffer(raw, np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)
    keys = ("d11-t0-n2", "d12-t0-n2")
    if type(stack) is _Body:
        body = _ablation(replay.ablate_primitives(keys[0]))
        group = _ablation(replay.ablate("entity-2"))
        _check_proof("body", body, stack.body, rgb, stack.body_xy)
        _require(all(np.array_equal(a, b) for a, b in zip(body, group, strict=True)),
                 "single bomb and source ablations differ", _JOINT)
        return tight_box(body[1])
    body, spark = (_ablation(replay.ablate_primitives(key)) for key in keys)
    joint = _ablation(replay.ablate_primitives(*keys))
    group = _ablation(replay.ablate("entity-2"))
    _check_proof("body", body, stack.body, rgb, stack.body_xy)
    _check_proof("spark", spark, stack.spark, rgb, stack.spark_xy)
    _require(not np.any(body[1] & spark[1]), "bomb body and spark masks overlap", _GEOMETRY)
    _require(np.array_equal(joint[1], body[1] | spark[1]), "joint mask differs from disjoint union", _JOINT)
    _require(np.array_equal(group[1], joint[1]), "entity-2 group ablation differs from joint mask", _JOINT)
    union = tuple(op(a, b) for op, a, b in zip((min, min, max, max), stack.body_xy, stack.spark_xy, strict=True))
    _check_proof("joint", joint, stack.joint, rgb, union)
    _check_proof("group", group, stack.joint, rgb, union)
    return tight_box(body[1])

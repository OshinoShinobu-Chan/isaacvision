"""Associate recorded room-door quads with observed door positions."""

import struct
from collections import Counter
from math import cos, floor, isclose, isfinite, radians, sin
from pathlib import Path
from xml.etree import ElementTree as ET

from ..capture.graphics import records
from ..io import digest
from ..replay.validation import require_type
from ..visual.assets import RESOURCE_TREES, asset_name, read_xml
from . import door_poses

_COLOROFFSET = (
    (35633, "fa8bb8488ef9368fbc683f83155c60fa45d3c6d22817835bb0b2eab6062f9a09"),
    (35632, "23d172985beb95687d968a4dc4780e074d5a2fe1e6d2b082651b56aaa10e5d47"),
)
_VIEWPORT = (0, 0, 854, 480)
DOOR_PROJECTION = (2 / 427, 0, 0, 0, 0, 2 / 240, 0, 0,
               0, 0, -0.001, 0, -1, -1, 0, 1)
_OFFSCREEN = (0, 0, 780, 468)
_WATER_PROJECTION = (2 / 780, 0, 0, 0, 0, 2 / 468, *DOOR_PROJECTION[6:])
_INWARD = ((1, 0), (0, 1), (-1, 0), (0, -1))
_NORMAL = "gfx/grid/door_01_normaldoor"
_SKINS = frozenset(f"gfx/grid/{name}.png" for name in (
    "door_00_shopdoor", "door_02b_chestroomdoor", "door_13_librarydoor",
    "door_00_diceroomdoor", "door_00_sacrificeroomdoor", "door_00_reddoor",
))
_ASSET_ERRORS = (OSError, ET.ParseError, ValueError, KeyError)
_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
_MAX_CANDIDATE_QUADS = 1024
_PLAIN = {"RedTint": "255", "GreenTint": "255", "BlueTint": "255", "AlphaTint": "255",
          "RedOffset": "0", "GreenOffset": "0", "BlueOffset": "0"}


def _asset(game, name):
    for tree in reversed(RESOURCE_TREES):
        path = game / tree / name
        try:
            return read_xml(path)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(name)


def _door_asset(value, suffix):
    value = require_type(value, str, "missing door asset name")
    value = asset_name(value, suffix)
    if not value.startswith("gfx/grid/door_") or value.count("/") != 2:
        raise ValueError("asset is not a room door")
    return value


def _skins(game):
    # FUN_006dda40 swaps sheets on the normal-door ANM2. Backdrop resources
    # list additional eligible sheets; the draw upload decides which was used.
    result = set(_SKINS)
    try:
        root = _asset(game, "backdrops.xml")
    except _ASSET_ERRORS:
        return result
    if root.tag == "backdrops" and root.get("gridgfxroot", "").lower() == "gfx/grid/":
        for backdrop in root.findall("backdrop"):
            if backdrop.get("door"):
                result.add(_door_asset("gfx/grid/" + backdrop.attrib["door"], ".png"))
    return result


def _number(value):
    if type(value) not in (int, float) or not -10000 <= value <= 10000:
        raise ValueError("invalid door coordinate")
    return value


def _anchor(door, scroll):
    # FUN_007b5a10 and FUN_006daef0 use the same 40-unit door grid.
    # FUN_006dd8a0 adds the render offset; FUN_006dda40 sets the ordinary
    # door's 15-unit inward offset separately. Match the actual rotated quad.
    dx, dy = _INWARD[door["slot"] % 4]
    x, y = _number(door["x"]), _number(door["y"])
    if x % 40 or y % 40:
        raise ValueError("door position does not lie on the room grid")
    return (floor((44.5 + (x - 60) * 0.65) * 2 + 0.5) / 2 + scroll[0] + 15 * dx,
            floor((29 + (y - 140) * 0.65) * 2 + 0.5) / 2 + scroll[1] + 15 * dy)


def _visible(element):
    visible = element.get("Visible", "true")
    if visible not in ("true", "false"):
        raise ValueError("invalid ANM2 visibility")
    return visible == "true"


def at_frame(track, frame):
    if track is None or not _visible(track):
        return None
    selected = None
    # FUN_00403990 advances while there is a next keyframe. Short tracks
    # retain their final keyframe until the whole animation ends.
    for key in track.findall("Frame"):
        selected = key
        delay = int(key.attrib["Delay"])
        if not 1 <= delay <= 4096:
            raise ValueError("invalid ANM2 delay")
        if frame < delay:
            break
        frame -= delay
    return selected if selected is not None and _visible(selected) else None


def door_layer(frame, anchor, side):
    # Only opaque, unmodified tracks have a measured geometric binding.
    # Alpha-varying keys remain in the separate counterfactual inventory.
    if any(frame.get(key) != value for key, value in _PLAIN.items()):
        raise ValueError("unsupported ANM2 layer color")
    x, y, w, h = (int(frame.attrib[key]) for key in ("XCrop", "YCrop", "Width", "Height"))
    if not (0 <= x < x + w <= 4096 and 0 <= y < y + h <= 4096):
        raise ValueError("invalid ANM2 crop")
    px, py = (_number(int(frame.attrib[key])) for key in ("XPivot", "YPivot"))
    tx, ty, sx, sy, angle = (_number(float(frame.attrib[key])) for key in
                             ("XPosition", "YPosition", "XScale", "YScale", "Rotation"))
    if frame.get("Interpolated", "false") != "false" or angle != 0 or sx <= 0 or sy <= 0:
        raise ValueError("unsupported ANM2 layer transform")
    c, s = cos(radians(90 * (side - 1))), sin(radians(90 * (side - 1)))
    corners = []
    for u, v in _CORNERS:
        a, b = tx + (u * w - px) * sx / 100, ty + (v * h - py) * sy / 100
        corners.append((anchor[0] + c * a - s * b, anchor[1] + s * a + c * b))
    return (x, y, x + w, y + h), tuple(corners)


def _layers(root, animation, frame, anchor, side, *, aligned=False):
    if root.tag != "AnimatedActor" or type(frame) is not int:
        raise ValueError("invalid door animation")
    phases = [a for a in root.findall("./Animations/Animation") if a.get("Name") == animation]
    if len(phases) != 1:
        raise ValueError("unknown or ambiguous door animation")
    phase, = phases
    if not 0 <= frame < int(phase.attrib["FrameNum"]) <= 4096:
        raise ValueError("invalid door frame")
    whole = at_frame(phase.find("RootAnimation"), frame)
    identity = {"XPosition": 0, "YPosition": 0, "XScale": 100, "YScale": 100, "Rotation": 0}
    if (whole is None or whole.get("Interpolated", "false") != "false"
            or any(whole.get(key) != value for key, value in _PLAIN.items())
            or any(float(whole.attrib[k]) != value for k, value in identity.items())):
        raise ValueError("unsupported ANM2 root transform")
    sheets = {}
    for node in root.findall("./Content/Spritesheets/Spritesheet"):
        key = node.attrib["Id"]
        if key in sheets:
            raise ValueError("duplicate ANM2 sheet")
        sheets[key] = asset_name("gfx/grid/" + node.attrib["Path"], ".png")
    layers = {}
    for node in root.findall("./Content/Layers/Layer"):
        key = node.attrib["Id"]
        if key in layers:
            raise ValueError("duplicate ANM2 layer")
        layers[key] = sheets[node.attrib["SpritesheetId"]]
    result, seen = Counter(), set()
    for track in phase.findall("./LayerAnimations/LayerAnimation"):
        key = track.attrib["LayerId"]
        if key in seen:
            raise ValueError("duplicate ANM2 layer track")
        seen.add(key)
        current = at_frame(track, frame)
        if current is not None:
            crop, corners = door_layer(current, anchor, side)
            if aligned:
                corners = tuple(map(door_poses.snap, corners))
            result[(layers[key], crop, corners)] += 1
    if not result or result.total() > 32:
        raise ValueError("no supported visible door layers")
    return result


def project_quad(p, uv, width, height):
    if (not all(isfinite(v) for vertex in p + uv for v in vertex)
            or any(v[2] != p[0][2] for v in p)):
        return None
    texels = [(u * width, v * height) for u, v in uv]
    rounded = [(round(u), round(v)) for u, v in texels]
    if any(abs(a - b) > 0.001 for q, r in zip(texels, rounded) for a, b in zip(q, r)):
        return None
    left, right = min(u for u, _ in rounded), max(u for u, _ in rounded)
    top, bottom = min(v for _, v in rounded), max(v for _, v in rounded)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    keys = [(left if not u else right, top if not v else bottom) for u, v in _CORNERS]
    points = dict(zip(rounded, p))

    def winding(triangle):
        (x, y), (a, b), (c, d) = triangle
        return (a - x) * (d - y) - (b - y) * (c - x)

    if (points.keys() != set(keys) or any(points[t] != v for t, v in zip(rounded, p))
            or winding(rounded[:3]) * winding(rounded[3:]) <= 0
            or set(rounded[:3]) & set(rounded[3:]) not in
            ({keys[0], keys[3]}, {keys[1], keys[2]})):
        return None
    return (left, top, right, bottom), tuple(points[key][:2] for key in keys)


def _geometry(trace, draws, uploads, relevant, water):
    programs, uniform = {}, {}
    found, unresolved = [], []
    viewport = None
    draw = 0
    candidate_quads = 0
    for kind, args in records(trace):
        if kind == "program":
            pid, shaders, attrs = args
            if pid in programs or len(dict(attrs)) != len(attrs):
                raise ValueError("ambiguous door shader attributes")
            names = {name: index for index, name in attrs}
            if len(names) != len(attrs):
                raise ValueError("ambiguous door shader attributes")
            programs[pid] = names if tuple((k, digest(s)) for k, s in shaders) == _COLOROFFSET else {}
        elif kind == "state":
            viewport = args[2:6]
            uniform = {}
        elif kind == "uniform":
            pid, typ, name, value = args
            key = pid, name
            if key in uniform:
                raise ValueError("duplicate draw uniform")
            uniform[key] = typ, value
        elif kind == "draw":
            pid, size, arrays = args
            entry = draws[draw]
            sampler = entry["samplers"].get("0")
            if sampler:
                w, h, sha = sampler["width"], sampler["height"], sampler["rgba_sha256"]
                aliases = uploads.get((w, h, sha), ())
                if any(name in relevant or name.startswith("gfx/grid/door_") for name in aliases):
                    candidate_quads += (size + 5) // 6
                    if candidate_quads > _MAX_CANDIDATE_QUADS:
                        raise ValueError("excessive door texture draw data")
                    attrs = programs.get(pid, {})
                    pt, uv = arrays.get(attrs.get(b"Position")), arrays.get(attrs.get(b"TexCoord"))
                    typ, matrix = uniform.get((pid, b"Transform"), (None, None))
                    tex = uniform.get((pid, b"Texture0"), (None, None))
                    off = (water and draw < water["draw"] and entry["target"] == water["source"])
                    direct = not water or (draw > water["draw"] and entry["target"] == water["target"])
                    projection = _WATER_PROJECTION if off else DOOR_PROJECTION
                    if (len(aliases) != 1 or pt is None or pt[:3] != (3, 0x1406, 0)
                            or uv is None or uv[:3] != (2, 0x1406, 0)
                            or not (off or direct) or viewport != (_OFFSCREEN if off else _VIEWPORT)
                            or typ != 0x8B5C or tex[0] != 0x8B5E
                            or struct.unpack_from("<II", tex[1]) != (0, sampler["texture"])
                            or not all(isclose(a, b, abs_tol=1e-7) for a, b in
                                       zip(struct.unpack("<16f", matrix), projection))):
                        unresolved.append(draw)
                    else:
                        points = list(struct.iter_unpack("<3f", pt[3]))
                        if off:
                            dx, dy = water["offset"]
                            points = [(x + dx, y + dy, z) for x, y, z in points]
                        texels = list(struct.iter_unpack("<2f", uv[3]))
                        if size % 6:
                            unresolved.append(draw)
                        for first in range(0, size - 5, 6):
                            quad = project_quad(points[first:first + 6], texels[first:first + 6], w, h)
                            if quad is None:
                                unresolved.append(draw)
                            else:
                                found.append(((draw, first // 3, 2), entry["target"], aliases[0], *quad))
            draw += 1
    return found, set(unresolved)


def _match(layers, geometry, skins, water):
    counts, hits, sheets = {}, [], {}
    ambiguous = False
    for span, target, sheet, crop, points in geometry:
        matches = [
            key for key in layers
            if (sheet == key[0] or (key[0] == _NORMAL + ".png" and sheet in skins))
            and crop == key[1]
            and all(abs(a - b) <= 1e-3 for p, q in zip(points, key[2]) for a, b in zip(p, q))
        ]
        if matches:
            hits.append(span)
            if len(matches) != 1:
                ambiguous = True
                continue
            key, = matches
            if sheets.setdefault(key[0], sheet) != sheet:
                ambiguous = True
            counts.setdefault(target, Counter())[key] += 1
    targets_ok = (counts.keys() == {water["source"], water["target"]} if water else len(counts) == 1)
    complete = not ambiguous and targets_ok and all(count == layers for count in counts.values())
    return complete, tuple(hits)


def _outside(layers):
    """Require the entire projected ANM2 envelope to clear the viewport."""
    points = [point for _, _, corners in layers for point in corners]
    xs, ys = zip(*points)
    return max(xs) < -.5 or min(xs) > 427.5 or max(ys) < -.5 or min(ys) > 240.5


def inspect_doors(game: Path, trace: bytes, draws: list, obs: dict, uploads: dict) -> dict:
    """Return JSON-compatible geometric door groups for one pinned IVG1 frame.

    A slot matches only when every visible layer has a corresponding two-triangle
    quad, no quad is shared by matched slots, and the group belongs to one
    target or both passes of the verified water transfer. Entirely out-of-view
    forms are tracked separately; they supply no visible instance or label.
    Ranges are zero-based ``[draw, first_triangle, 2]`` entries. Extra candidate
    draws make the result unresolved even when some slots have matched ranges.

    Args:
        game: Local game installation containing the ANM2 and backdrop assets.
        trace: Recorded IVG1 command stream for the observed frame.
        draws: Exact inventory from ``segment.draw_groups(trace)``.
        obs: Frame-local ``offline_candidates`` observation.
        uploads: Exact RGBA upload index from ``assets.upload_index``.
    """
    from ..capture.segment import draw_groups
    from .floor import inspect_floor

    doors = []
    try:
        if not isinstance(obs, dict) or type(trace) is not bytes or not isinstance(uploads, dict):
            raise ValueError("invalid door evidence inputs")
        if "bind_token" in obs and (not isinstance(obs["bind_token"], str)
                                    or trace[4:68].decode("ascii") != obs["bind_token"]):
            raise ValueError("door observation does not match IVG1 token")
        raw = obs.get("doors")
        if not isinstance(raw, list) or len(raw) > 8:
            raise ValueError("invalid door inventory")
        slots = [d.get("slot") if isinstance(d, dict) else None for d in raw]
        if any(type(s) is not int or not 0 <= s < 8 for s in slots) or len(set(slots)) != len(slots):
            raise ValueError("invalid or duplicate door slot")
        ordered = sorted(raw, key=lambda d: d["slot"])
        doors = [{"slot": d["slot"], "status": "unresolved", "ranges": []} for d in ordered]
        if not doors:
            return {"status": "unresolved", "reason": "no_observed_doors", "doors": []}
        scroll = _number(obs["scroll_x"]), _number(obs["scroll_y"])
        anchors = [_anchor(d, scroll) for d in ordered]
        if draw_groups(trace) != draws:
            raise ValueError("draw inventory does not match IVG1")
        window = door_poses.window(trace, draws)
        skins = _skins(game)
        models, relevant, assets = [], set(), {}
        legacy = any(not any(k in d for k in ("sprite", "animation", "animation_frame")) for d in ordered)
        legacy_names = set()
        if legacy:
            for draw in draws:
                sampler = draw["samplers"].get("0")
                if not sampler:
                    continue
                key = sampler["width"], sampler["height"], sampler["rgba_sha256"]
                for asset in uploads.get(key, ()):
                    if asset.startswith("gfx/grid/door_") and asset.endswith(".png"):
                        name = _NORMAL + ".anm2" if asset in skins else asset[:-4] + ".anm2"
                        legacy_names.add(_door_asset(name, ".anm2"))
            if len(legacy_names) > 16:
                raise ValueError("excessive legacy door assets")
        for door, anchor in zip(ordered, anchors):
            forms = []
            models.append(forms)
            try:
                if any(k in door for k in ("sprite", "animation", "animation_frame")):
                    choices = [(_door_asset(door.get("sprite"), ".anm2"),
                                door["animation"], door["animation_frame"])]
                else:
                    # Old observations lack sprite metadata. Only the static
                    # opened/closed forms of the actual sheet are supported.
                    choices = [(name, phase, 0) for name in sorted(legacy_names)
                               for phase in ("Opened", "Closed")]
            except (ValueError, KeyError):
                continue
            for name, phase, frame in choices:
                if name not in assets:
                    try:
                        assets[name] = _asset(game, name)
                    except _ASSET_ERRORS:
                        assets[name] = None
                if assets[name] is None:
                    continue
                try:
                    aligned = (window is not None and window.slot == door["slot"] == 3
                               and name == _NORMAL + ".anm2")
                    layers = _layers(assets[name], phase, frame, anchor, door["slot"] % 4, aligned=aligned)
                except (ValueError, KeyError):
                    continue
                forms.append(layers)
                relevant.update(key[0] for key in layers)
        if _NORMAL + ".png" in relevant:
            relevant.update(skins)
        surface = inspect_floor(trace, draws, obs)
        water = surface.get("water_transfer")
        geometry, unassigned = _geometry(trace, draws, uploads, relevant, water)
    except (ValueError, KeyError) as exc:
        return {"status": "unresolved", "reason": str(exc), "doors": doors}

    candidates, claims = [], Counter()
    for forms in models:
        complete, plausible = set(), set()
        for layers in forms:
            fits, hits = _match(layers, geometry, skins, water)
            plausible.update(hits)
            if fits:
                complete.add(hits)
        candidates.append(complete)
        claims.update(plausible)
    assigned = set()
    evidence = {span: {"target": target, "texture": sheet, "crop": list(crop)}
                for span, target, sheet, crop, _ in geometry}
    for door, options, forms in zip(doors, candidates, models, strict=True):
        if len(options) == 1:
            spans, = options
            if all(claims[span] == 1 for span in spans):
                door.update(status="matched", ranges=[list(span) for span in spans],
                            quads=[{"range": list(span), **evidence[span]} for span in spans])
                assigned.update(spans)
        elif (not options and forms and not water and surface["status"] == "matched"
              and all(_outside(layers) for layers in forms)):
            door.update(status="outside_viewport")
    unassigned.update(span[0] for span, *_ in geometry if span not in assigned)
    matched = all(door["status"] != "unresolved" for door in doors) and not unassigned
    reason = "matched_visible_door_layers" if matched else "incomplete_or_ambiguous_door_evidence"
    return {"status": "matched" if matched else "unresolved", "reason": reason,
            "doors": doors, "unresolved_draws": sorted(unassigned)}

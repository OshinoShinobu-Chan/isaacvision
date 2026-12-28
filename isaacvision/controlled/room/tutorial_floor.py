"""Recognize the precomposed basement start-room tutorial floor appearance.

This module checks only the floor surface template seen in a single bound frame.
It does not classify walls, doors, entities, HUD or training eligibility.
"""

from __future__ import annotations

import struct
from io import BytesIO
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from ..capture.graphics import records
from ..capture.segment import draw_groups
from ..io import digest, read
from ..visual.assets import RESOURCE_TREES
from .floor import FLOOR_SURFACE, floor_bands
from .walls import FLOOR_BOX, FLOOR_OUTLINE

__all__ = ["inspect_tutorial_floor", "start_room", "tutorial_area"]

# Local v1.7.9b mechanism used only as an appearance boundary:
# 00711e60 initializes the default start-room index 0x54 and logs CURRENT ROOM INDEX;
# 00890160:1085 calls 0088f3f0 only for stage 1, stage types other than 4/5, when
# that start-room index matches; 0088f3f0 composites the controls overlay, while
# 00898850 loads controls.anm2 and controls_buttons.anm2. This proves the baked
# tutorial-floor appearance, not RoomType == 1 (ordinary room).

# Actual v1.7.9b assets (resources-dlc3 overrides resources for controls.png).
_ATLAS = "gfx/backdrop/01_lbasementfloor.png"
_CONTROLS = "gfx/backdrop/controls.png"
_BUTTONS = "gfx/backdrop/controls_buttons.png"
_ATLAS_SIZE = (1024, 364)
_CONTROLS_SIZE = (325, 3552)
_BUTTONS_SIZE = (256, 256)
_CONTROLS_FRAME = (0, 0, 325, 96)  # controls.anm2, DLC3 Controls frame 0
_TILE = (338, 182)
_FLOOR_RECT = (52, 52, 390, 234)
_INK = (68, 47, 47)
_PALETTE_TOL = 1
_BLEND_TOL = 1.0
_MIN_OVERLAY_MATCH = 0.98
_MIN_TILE_MATCH = 0.80
_MAX_ASSET_BYTES = 16 << 20

# The measured launcher, room mapping and sole Mod must agree as a unit.
_START_DRIVER = {
    "capture/game.py": "731bc537bbc77ad50584b5a102e6c897cf0e893d8544ead59fbc3823d22214f9",
    "capture/impact.py": "60be2feec44798b1017430ddbd550594f2fc59f5e6bdc8e2a3ee841fa6978e96",
    "capture/display.py": "222ffbc3e67e3532b395168e5dc1065806dce4d3a5f0135042b95c250322af5f",
    "capture/room_seeds.py": "40da6ca422ccd509faa7d4c9882b65185556bbfd5ed58be9f3e09e16e95c9a79",
    "planning/rooms.py": "f6dd67accf8f2167f3d1e8ef4feabb24a211035010697a2fdbebc78df312b18f",
}
_START_MOD = "4def75a95650357a0e79c6a3c57b8a442a78ae1a4b00600c2de31bef4bd71d9d"


class _Reject(ValueError):
    """Internal rejection carrying one stable unresolved reason."""


def _asset_path(game: Path, name: str) -> Path:
    for tree in reversed(RESOURCE_TREES):
        path = game / tree / name
        if path.is_file():
            return path
    raise _Reject("floor_asset_missing")


def _image(game: Path, name: str, size: tuple[int, int]) -> np.ndarray:
    try:
        data = read(_asset_path(game, name), _MAX_ASSET_BYTES)
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.size != size:
                raise _Reject("invalid_floor_assets")
            return np.asarray(image.convert("RGBA"))
    except _Reject:
        raise
    except (OSError, ValueError, TypeError):
        raise _Reject("invalid_floor_assets") from None


def _assets(game: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    atlas = _image(game, _ATLAS, _ATLAS_SIZE)
    controls = _image(game, _CONTROLS, _CONTROLS_SIZE)
    buttons = _image(game, _BUTTONS, _BUTTONS_SIZE)
    tile_w, tile_h = _TILE
    top = atlas[:tile_h]
    if top.shape != (tile_h, _ATLAS_SIZE[0], 4) or np.any(top[:, :3 * tile_w, 3] != 255):
        raise _Reject("invalid_floor_assets")
    tiles = [top[:, col * tile_w:(col + 1) * tile_w, :3].copy() for col in range(3)]
    left, y0, right, y1 = _CONTROLS_FRAME
    frame = controls[y0:y1, left:right]
    ink = np.array(_INK, dtype=np.uint8)
    if np.any((frame[:, :, 3] > 0) & np.any(frame[:, :, :3] != ink, axis=2)):
        raise _Reject("invalid_floor_assets")
    if not np.any(frame[:, :, 3] > 0):
        raise _Reject("invalid_floor_assets")
    if np.any((buttons[:, :, 3] > 0) & np.any(buttons[:, :, :3] != ink, axis=2)):
        raise _Reject("invalid_floor_assets")
    palette = np.unique(np.concatenate([tile.reshape(-1, 3) for tile in tiles]), axis=0)
    if len(palette) > 128:
        raise _Reject("invalid_floor_assets")
    return tiles, palette.astype(np.int16), frame


def _floor_input(floor: dict, materials: dict, draw_count: int) -> int:
    if not isinstance(floor, dict) or floor.get("status") != "matched":
        raise _Reject("floor_not_matched")
    if floor.get("water_transfer") is not None:
        raise _Reject("floor_water_transfer")
    draw = floor.get("draw")
    if type(draw) is not int or not 0 <= draw < draw_count:
        raise _Reject("invalid_floor_draw")
    box = floor.get("floor_box")
    if not isinstance(box, dict) or set(box) != set(FLOOR_BOX):
        raise _Reject("unsupported_floor_geometry")
    for key, expected in FLOOR_BOX.items():
        value = box.get(key)
        if (type(value) not in (int, float) or not isfinite(value)
                or abs(value - expected) > 1e-9):
            raise _Reject("unsupported_floor_geometry")
    outline = floor.get("floor_outline")
    if not isinstance(outline, list) or len(outline) != len(FLOOR_OUTLINE):
        raise _Reject("unsupported_floor_geometry")
    for point, expected in zip(outline, FLOOR_OUTLINE, strict=True):
        if (not isinstance(point, dict) or set(point) != {"x", "y"}
                or any(type(point.get(axis)) not in (int, float)
                       or not isfinite(point[axis])
                       or abs(point[axis] - expected[axis]) > 1e-9 for axis in ("x", "y"))):
            raise _Reject("unsupported_floor_geometry")

    if (not isinstance(materials, dict) or not isinstance(materials.get("draws"), list)
            or len(materials["draws"]) != draw_count):
        raise _Reject("material_report_mismatch")
    hits, count = [], 0
    for index, entry in enumerate(materials["draws"]):
        if not isinstance(entry, list):
            raise _Reject("material_report_mismatch")
        for source in entry:
            if not isinstance(source, dict) or not isinstance(source.get("kind"), str):
                raise _Reject("material_report_mismatch")
            if source["kind"] == "floor_surface":
                hits.append((index, source))
                count += 1
    if count != 1 or hits[0][0] != draw:
        raise _Reject("invalid_floor_material")
    source = hits[0][1]
    if (source.get("unit") != "0" or source.get("paths") != []
            or set(source) != {"unit", "paths", "kind"}):
        raise _Reject("invalid_floor_material")
    return draw


def _raw_floor(trace: bytes, sampler: dict) -> bytes:
    if not isinstance(sampler, dict) or set(sampler) != {
            "texture", "width", "height", "rgba_sha256"}:
        raise _Reject("invalid_floor_sampler")
    texture = sampler.get("texture")
    width, height = sampler.get("width"), sampler.get("height")
    sha = sampler.get("rgba_sha256")
    if (type(texture) is not int or width != FLOOR_SURFACE[0] or height != FLOOR_SURFACE[1]):
        raise _Reject("invalid_floor_sampler")
    found = []
    for kind, args in records(trace):
        if kind == "texture" and args[0] == texture:
            found.append(args)
    if len(found) != 1:
        raise _Reject("invalid_floor_texture")
    _, raw_width, raw_height, *spec, pixels = found[0]
    if (raw_width, raw_height, *spec) != FLOOR_SURFACE:
        raise _Reject("invalid_floor_texture")
    if pixels is None or len(pixels) != FLOOR_SURFACE[0] * FLOOR_SURFACE[1] * 4:
        raise _Reject("floor_raw_payload_unavailable")
    if not isinstance(sha, str) or len(sha) != 64 or digest(pixels) != sha:
        raise _Reject("invalid_floor_texture")
    return pixels


def _classify_crop(crop: np.ndarray, palette: np.ndarray):
    """Split a 338x182 RGB floor crop into atlas-base and tutorial-ink pixels."""
    uni, inverse = np.unique(crop.reshape(-1, 3), axis=0, return_inverse=True)
    if len(uni) > 1024:
        raise _Reject("floor_palette_mismatch")
    colors = uni.astype(np.int16)
    ink = np.array(_INK, dtype=np.int16)
    base_ok = np.zeros(len(colors), dtype=bool)
    ink_ok = np.zeros(len(colors), dtype=bool)
    alphas = np.arange(1, 255, dtype=np.float64)[:, None, None] / 255.0
    blend = alphas * ink + (1.0 - alphas) * palette[None, :, :]
    for i, color in enumerate(colors):
        if np.abs(palette - color).max(axis=1).min() <= _PALETTE_TOL:
            base_ok[i] = True
        elif (np.abs(color - ink).max() <= _BLEND_TOL
              or np.abs(blend - color).max(axis=2).min() <= _BLEND_TOL):
            ink_ok[i] = True
    if not (base_ok | ink_ok).all():
        raise _Reject("floor_palette_mismatch")
    flat = inverse.reshape(crop.shape[:2])
    return base_ok[flat], ink_ok[flat]


def _match_overlay(crop: np.ndarray, palette: np.ndarray, frame: np.ndarray) -> tuple[float, int]:
    """Template-match the actual controls.png frame against the floor ink pixels."""
    alpha = frame[:, :, 3]
    ys, xs = np.where(alpha > 0)
    values = alpha[ys, xs]
    groups = {}
    for value in np.unique(values):
        selected = values == value
        groups[int(value)] = (ys[selected], xs[selected])
    height, width = crop.shape[:2]
    fh, fw = frame.shape[:2]
    uni, inverse = np.unique(crop.reshape(-1, 3), axis=0, return_inverse=True)
    inverse = inverse.reshape(height, width)
    colors = uni.astype(np.int16)
    ink = np.array(_INK, dtype=np.int16)
    masks = {}
    for value in groups:
        a = value / 255.0
        if value == 255:
            ok_color = np.abs(colors - ink).max(axis=1) <= _BLEND_TOL
        else:
            blend = (a * ink + (1.0 - a) * palette)[None, :, :]
            ok_color = (np.abs(blend - colors[:, None, :]).max(axis=2).min(axis=1)
                        <= _BLEND_TOL)
        masks[value] = ok_color[inverse]
    total = len(ys)
    if not total:
        raise _Reject("invalid_floor_assets")
    best, best_count = -1, 0
    for dy in range(height - fh + 1):
        for dx in range(width - fw + 1):
            matched = 0
            for value, (yy, xx) in groups.items():
                matched += int(masks[value][yy + dy, xx + dx].sum())
            if matched > best:
                best, best_count = matched, 1
            elif matched == best:
                best_count += 1
    if best_count != 1:
        raise _Reject("ambiguous_tutorial_overlay")
    return best / total, best


def inspect_tutorial_floor(game, trace, draws, obs, floor, materials) -> dict:
    """Report the basement start-room tutorial floor template in one bound frame.

    Args:
        game: Path to the isolated v1.7.9b installation containing the actual
            floor atlas and tutorial controls textures.
        trace: Bound IVG1 draw stream for the observed single presentation.
        draws: Exact draw inventory matching ``trace`` from
            ``segment.draw_groups``.
        obs: Frame-local observation mapping used only for its bound token.
        floor: Floor evidence from ``floor.inspect_floor`` for this frame.
        materials: Material report from ``materials.material_report`` for this
            frame, used only to locate the single floor-surface draw.

    Returns:
        JSON-compatible mapping with exactly ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``room_type_id``.  This
        template check always leaves ``room_type_id`` as ``None``: a frame's
        floor surface proves the tutorial floor appearance, not the semantic
        ordinary room type 1.

    Notes:
        Only the supported basic 1x1 rectangular floor surface with a single
        raw RGB upload payload is accepted.  The sampled floor texture must be
        an uploaded payload with saved pixels rather than an opaque render
        target.  Observation room-type/room-index numbers are never consulted;
        local decompilation links the baked controls overlay only to the
        start-room index condition, which is not a room-type proof.
    """
    try:
        token = obs.get("bind_token") if isinstance(obs, dict) else None
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not isinstance(obs, dict) or not isinstance(floor, dict)
                or not isinstance(materials, dict)
                or not isinstance(game, (str, Path)) or not (0 < len(draws) <= 8192)
                or not isinstance(token, str) or len(token) != 64
                or trace[:4] != b"IVG1" or trace[4:68] != token.encode("utf-8")):
            raise _Reject("floor_observation_not_bound")
        if draw_groups(trace) != draws:
            raise _Reject("draw_inventory_mismatch")
        floor_draw = _floor_input(floor, materials, len(draws))
        draw = draws[floor_draw]
        target = draw.get("target")
        if (draw.get("id") != f"draw-{floor_draw}" or type(target) is not int
                or not target or draw.get("triangles") != 2):
            raise _Reject("invalid_floor_draw")
        samplers = draw.get("samplers")
        if not isinstance(samplers, dict) or set(samplers) != {"0"}:
            raise _Reject("invalid_floor_sampler")
        sampler = samplers["0"]
        raw = _raw_floor(trace, sampler)

        try:
            bands = floor_bands(raw)
        except ValueError:
            raise _Reject("unsupported_floor_stencil") from None
        if bands != [_FLOOR_RECT]:
            raise _Reject("unsupported_floor_stencil")
        surface = np.frombuffer(raw, dtype=np.uint8).reshape(FLOOR_SURFACE[1], FLOOR_SURFACE[0], 4)
        left, top, right, bottom = _FLOOR_RECT
        crop = surface[top:bottom, left:right, :3]

        tiles, palette, frame = _assets(Path(game))
        base_mask, ink_mask = _classify_crop(crop, palette)
        if int(base_mask.sum()) * 2 <= crop.shape[0] * crop.shape[1]:
            raise _Reject("floor_atlas_mismatch")
        best_tile = max(
            float(np.all(crop == tile, axis=2)[base_mask].mean()) for tile in tiles)
        if best_tile < _MIN_TILE_MATCH:
            raise _Reject("floor_atlas_mismatch")
        if int(ink_mask.sum()) < int((frame[:, :, 3] > 0).sum()):
            raise _Reject("tutorial_overlay_missing")
        coverage, _ = _match_overlay(crop, palette, frame)
        if coverage < _MIN_OVERLAY_MATCH:
            raise _Reject("tutorial_overlay_missing")
        return {
            "status": "candidate",
            "reason": "basement_start_tutorial_floor_template; room_type_id_unproven_from_single_frame",
            "room_type_id": None,
        }
    except _Reject as exc:
        reason = exc.args[0]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error):
        reason = "invalid_trace"
    return {"status": "unresolved", "reason": reason, "room_type_id": None}


def tutorial_area(game: Path) -> np.ndarray:
    """Locate all controls.png strokes and their one-texel neighbours on the 854×480 grid."""
    _, _, tile = _assets(game)
    ink = (tile[:, :, 3] > 0).repeat(2, axis=0).repeat(2, axis=1)
    if digest(ink.tobytes()) != "fbc6aab05b40ac11d18fb8e3621de09645bf6383660234c2493e8894127a1a67":
        raise _Reject("invalid_tutorial_strokes")
    area = np.zeros((480, 854), bool)
    region = area[120:312, 103:753]
    region[:] = ink
    for axis in (0, 1):
        for shift in (-2, 2):
            region |= np.roll(ink, shift, axis=axis)
    return area


def start_room(game, appearance, evidence, model_rgb, floor_mask, *, floor_control=None):
    """Test the visible controls in a previously verified dry three-door composition.

    This rule is local to the fresh, normal-mode, isolated Linux launcher.
    Never use this mapping for saves, challenges, player captures, other Mods
    or a generic room with a similar floor. A mismatch rejects the type alone.
    """
    unknown = {"status": "unresolved", "reason": "unverified_start_room", "room_type_id": None}
    env = evidence.environment
    obs = evidence.observation["offline_candidates"]
    # 00711e60:216,404-448: the normal new-run path starts at 0x54. Thus
    # both comparisons in 00890160:1077-1087 select the starting cell.
    # 00706f00:2239-2259,2283 and 007e70e0:37 select type 1 on that path.
    # Lock the launcher (empty prefix + normal start), sole Mod (new seed,
    # frame-1 assertion), and reject any evidence of a transition or rewrite.
    capture = env.get("capture")
    if type(capture) is not dict:
        return unknown
    if (appearance.get("status") != "candidate" or appearance.get("room_type_id") is not None
            or env.get("config", {}).get("progress") != "fresh"
            or env.get("game", {}).get("version") != "Repentance v1.7.9b.J835"
            or any(capture.get(name) != pin for name, pin in _START_DRIVER.items())
            or env.get("mods") != {"ivcontrol": _START_MOD}
            # Neither delayed batches nor viewport commands exist in a fresh start.
            or any(k in obs for k in ("volley_tick", "volley_count", "view_index", "view_count", "impact"))
            or obs.get("greedy") is not False or type(obs.get("tick")) is not int
            or not 0 <= obs["tick"] <= 30):
        return unknown
    frame = 75 + obs["tick"]
    vetoes = {"difficulty": 0, "stage": 1, "stage_type": 0, "room_index": 0x54,
              "enter_door": -1, "frame": frame, "room_frame": frame, "curses": 0,
              "type": 1, "config_type": 1}
    if any(type(obs.get(k)) is not int or obs[k] != v for k, v in vetoes.items()):
        return unknown
    # controls.png frame 0 at measured tile offset (7,31); compare every
    # stroke and its one-texel neighbourhood after all lighting and HUD.
    # Every one of these RGB samples must also be lost on floor ablation.
    try:
        area = tutorial_area(Path(game))
    except _Reject:
        return unknown
    rgb = np.frombuffer(model_rgb, np.uint8).reshape(480, 854, 3)
    baseline = "c27f6a38c581435f5548d0886d1e8fbf1ec52075a45d9f5545949fc9b6334c52"
    expected = baseline
    if floor_control is not None:
        # Only after a complete proof of the overlaid light and/or shadow:
        # require the measured final colors AND the ablated floor colors.
        background, expected = floor_control
        original = np.frombuffer(background, np.uint8).reshape(480, 854, 3)
        if digest(original[area].tobytes()) != baseline:
            return unknown
    if not floor_mask[area].all() or digest(rgb[area].tobytes()) != expected:
        return {**unknown, "reason": "tutorial_strokes_occluded_or_changed"}
    return {"status": "candidate", "reason": "visible_new_run_controls_and_closed_room", "room_type_id": 1}

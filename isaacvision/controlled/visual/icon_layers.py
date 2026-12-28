"""Opt-in visual comparisons for isolated 480p item and trinket layers."""

import re
import struct
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

from PIL import Image

from ..capture.graphics import records
from ..io import canonical, digest, fingerprint
from ..replay.atlas_edits import atlas_quad
from ..replay.materials import SPRITE_SHADER, rectangles
from ..replay.ownership import GOLD_SHADERS
from ..room.doors import DOOR_PROJECTION
from ..room.floor import (
    FLOOR_OFFSCREEN,
    FLOOR_OFFSCREEN_TRANSFORM,
    FLOOR_ROOM_TRANSFORM,
    FLOOR_VIEWPORT,
)
from .assets import collectible_textures, item_sheets, supplements

# All 721 v1.7.9b collectible keys bound to their actual 32×32 upload bytes.
_POOL_SHA256 = "64f104c37893e9beb3fcf37f5a56b343ccb1aac2af236304e1f78b08d5a1420e"
_TRINKETS_SHA256 = "5818c49638d6cae58dbd8b3ad19e52a4169ddb396a3d9c448578189cef18c50e"
_STRIP = "739a6e179b25ef716ae86de8a8344fab3e2400b4b8fa6d7e33f1d0856628ae0b"
_STRIP_UV = {(32 * n, 0, 32 * (n + 1), 32): n for n in range(4)}


def item_candidates(icons: object) -> frozenset[str]:
    """Verify the complete item ID-to-image mapping, including visual aliases."""
    if type(icons) is not dict or any(type(k) is not str for k in icons):
        raise ValueError("invalid icon comparison inventory or key")
    keys = frozenset(k for k in icons if k.startswith("item-"))
    if len(keys) != 721:
        raise ValueError("incomplete 721 item- candidate inventory")
    if any(not re.fullmatch(r"item-[1-9][0-9]{0,2}", k) for k in keys):
        raise ValueError("non-canonical item candidate key")
    if any(int(k[5:]) > 732 for k in keys):
        raise ValueError("item candidate outside collectible range")
    if (any(type(icons[k]) is not bytes or len(icons[k]) != 4096 for k in keys)
            or digest(canonical({k: digest(icons[k]) for k in keys})) != _POOL_SHA256):
        raise ValueError("changed item comparison inventory")
    return keys


def trinket_candidates(icons: object) -> frozenset[str]:
    """Bind the 188 base identities and all four frames of the wide upload."""
    if type(icons) is not dict or any(type(k) is not str for k in icons):
        raise ValueError("invalid trinket inventory")
    keys = frozenset(k for k in icons if k.startswith("trinket-"))
    if (len(keys) != 191 or any(type(icons[k]) is not bytes or len(icons[k]) != 4096 for k in keys)
            or digest(canonical({k: digest(icons[k]) for k in keys})) != _TRINKETS_SHA256):
        raise ValueError("incomplete or changed trinket inventory")
    return keys


def comparison_textures(game: Path, visual: dict) -> dict[str, bytes]:
    """Keep every 32px tile, including all four alternatives in trinket 20.

    A tile here is a comparison input. Its applicability, animation and
    availability in a specific slot are separate proof obligations.
    """
    result = collectible_textures(game, visual)
    extra = supplements(game)
    found = set()
    for kind, number, name in item_sheets(game):
        if kind != "trinket":
            continue
        spec = visual["textures"][name]
        rel = spec["path"]
        if number in found or rel not in (f"resources/{name}", f"resources-dlc3/{name}"):
            raise ValueError("invalid trinket metadata")
        found.add(number)
        path = extra.get(rel, game / rel)
        if fingerprint(path) != spec["sha256"]:
            raise ValueError("changed trinket image")
        count = 4 if number == 20 else 1
        with Image.open(path, formats=["PNG"]) as image:
            if image.size != (32 * count, 32):
                raise ValueError("unreviewed trinket tile layout")
            rgba = image.convert("RGBA").convert("RGBa")
        if digest(rgba.tobytes()) != spec["rgba_sha256"]:
            raise ValueError("unexpected trinket texels")
        for i in range(count):
            key = f"trinket-{number}" + (f"-tile{i}" if count > 1 else "")
            result[key] = rgba.crop((32*i, 0, 32*i+32, 32)).tobytes()
    if len(found) != 188:
        raise ValueError("incomplete v1.7.9b trinket inventory")
    return result


_HUD = {
    ("active_items_top_left", "active_primary"): ("item-", (48, 24, 112, 88)),
    ("active_items_top_left", "active_secondary"): ("item-", (30, 24, 62, 56)),
    ("pocket", "pocket_slot_0"): ("item-", (750, 408, 814, 472)),
    ("held_trinkets", "trinket_0"): ("trinket-", (88, 392, 152, 456)),
    ("held_trinkets", "trinket_1"): ("trinket-", (40, 344, 104, 408)),
}
_SAMPLER = (32, 32, 6408, 9728, 9728, 33071, 33071)
# FUN_008f9cc0:671 ff. Grid membership comes from the actual item and
# empty-marker quads, independent of the requested inventory or expansion.
_INVENTORY = "aff0ba0ada7933a22a2f3b5bb56bda2e77fed7ee744b58a38f03de45e0609b76"
_CELLS = {(x, y, x + 32, y + 32): 6 * j + i
          for j, y in enumerate((90, 114)) for i, x in enumerate(range(116, 260, 24))}
_SHADOW = struct.pack("<4f", 0, 0, 0, 0.3) * 6
_WHITE = struct.pack("<4f", 1, 1, 1, 1) * 6
_BLACK = struct.pack("<4f", 0, 0, 0, 1) * 6
_GREY = struct.pack("<4f", 0.5, 0.5, 0.5, 0.5) * 6


def _layers(trace, draws, groups):
    """Only whole untagged draws with exact per-vertex color, position and UV."""
    programs, textures = {}, {}
    spans = Counter(r["draw"] for g in groups for r in g["ranges"])
    free = {r["draw"] for g in groups if g["source"] is None for r in g["ranges"]
            if spans[r["draw"]] == 1 and r["first"] == 0
            and r["count"] == draws[r["draw"]]["triangles"]}
    i, target, projected = -1, None, set()
    for kind, data in records(trace):
        if kind == "texture":
            textures[data[0]] = data[1:8]
        elif kind == "program":
            pid, shaders, attrs = data
            programs[pid] = tuple(digest(raw) for _, raw in shaders), {name: k for k, name in attrs}
        elif kind == "state":
            target = data[0] if data[2:6] == FLOOR_VIEWPORT else None
            projected.clear()
        elif kind == "uniform":
            pid, typ, name, raw = data
            if name == b"Transform":
                projected.discard(pid)
                if typ == 0x8B5C and all(isclose(a, b, abs_tol=1e-7)
                                         for a, b in zip(struct.unpack("<16f", raw), DOOR_PROJECTION)):
                    projected.add(pid)
        elif kind == "draw":
            i += 1
            pid, count, arrays = data
            samplers = draws[i]["samplers"]
            if (i not in free or samplers.keys() != {"0"} or count % 6 or count > 78
                    or pid not in projected or not target or draws[i]["target"] != target):
                continue
            tex = samplers["0"]
            shader, attrs = programs[pid]
            inventory = tex["rgba_sha256"] == _INVENTORY
            strip = tex["rgba_sha256"] == _STRIP
            expected = (32, 16, *_SAMPLER[2:]) if inventory else _SAMPLER
            if strip:
                # FUN_008fe610:72. Only the isolated, non-golden pair uses
                # the strip edit. Both layers must sample the same column.
                expected = (128, 32, *_SAMPLER[2:])
                if (shader != SPRITE_SHADER or count != 12 or attrs.get(b"TexCoord") != 2
                        or attrs.get(b"TextureSize") != 5 or arrays.get(5) != (
                            2, 0x1406, 0, struct.pack("<2f", 128, 32) * count)):
                    continue
            if shader not in (SPRITE_SHADER, GOLD_SHADERS) or textures[tex["texture"]] != expected:
                continue
            xy = rectangles(arrays.get(attrs.get(b"Position")), 3, (2, 2))
            uv = rectangles(arrays.get(attrs.get(b"TexCoord")), 2, expected[:2])
            colors = arrays.get(attrs.get(b"Color"))
            if (len(xy) != count // 6 or len(uv) != len(xy)
                    or strip and (uv[0] not in _STRIP_UV or uv[0] != uv[1])
                    or not strip and not inventory and uv != [(0, 0, 32, 32)] * len(xy)
                    or not colors or colors[:3] != (4, 0x1406, 0)):
                continue
            for j, box in enumerate(xy):
                yield (i, j, len(xy), box, shader, colors[3][j*96:(j+1)*96],
                       tex["texture"], target, tex["rgba_sha256"], uv[j])


def _shift(box, x, y):
    return tuple(a + b for a, b in zip(box, (x, y, x, y)))


def _pair(layers, box, *, outlined=False, split_plain=False):
    step = (box[2] - box[0]) // 16
    offset = _shift(box, step, step)
    border = [_shift(box, *xy) for xy in ((2, 0), (0, 2), (0, -2), (-2, 0))] if outlined else []
    candidates = [entry for entry in layers if entry[3] in (offset, box, *border)]
    if len(candidates) not in (2, 2 + len(border)):
        return None
    first, last = candidates[0], candidates[-1]
    if (first[3:6] != (offset, SPRITE_SHADER, _SHADOW) or last[3] != box or last[5] != _WHITE
            or any(t[6:] != first[6:] for t in candidates)):
        return None
    if first[0] == last[0]:
        if any(t[1:3] != (j, len(candidates)) for j, t in enumerate(candidates)):
            return None
        if len(candidates) > 2 and any(t[3:6] != (b, SPRITE_SHADER, _BLACK)
                                       for t, b in zip(candidates[1:-1], border, strict=True)):
            return None
        return (first[0],), first[7], first[8]
    if (len(candidates) == 2 and first[1:3] == last[1:3] == (0, 1)
            and first[0] + 1 == last[0]
            and (last[4] == GOLD_SHADERS or split_plain and last[4] == SPRITE_SHADER)):
        return (first[0], last[0]), first[7], first[8]
    return None


def _grid(layers, markers, item_hashes):
    cells, occupied, selected, targets = {}, {}, [], set()
    for draw, index, _, box, shader, color, _, target, _, uv in markers:
        cell = _CELLS.get(box)
        if cell is None or shader != SPRITE_SHADER:
            return {}
        targets.add(target)
        if (uv, color) == ((0, 0, 16, 16), _WHITE):
            selected.append((cell, draw, index * 2, 2))
        elif (uv, color) == ((16, 0, 32, 16), _GREY) and cell not in cells:
            cells[cell] = (draw, index * 2, 2)
        else:
            return {}
    for box, index in _CELLS.items():
        pair = _pair(layers, box)
        if pair is None:
            continue
        ids, target, sha = pair
        if len(ids) != 1 or sha not in item_hashes or index in cells:
            return {}
        targets.add(target)
        occupied[index] = ids[0]
        cells[index] = (ids[0], 0, 4)
    if len(targets) != 1 or len(selected) > 1 or any(s[0] not in cells for s in selected):
        return {}
    for cols in (4, 6):
        if cells.keys() == {i for i in range(12) if i % 6 < cols}:
            spans = tuple((i, *cells[i]) for i in sorted(cells))
            return {"visible_grid": f"grid_2x{cols}", "cells": spans,
                    "selection": selected[0] if selected else None, "occupied": occupied}
    return {}


def hud_layers(trace, draws, groups, icons):
    """Identify every layer of an isolated HUD icon in the pinned 480p layout.

    The pinned HUD normally batches both layers. A golden foreground can
    switch programs and split the pair. Never edit a shared texture on
    other draws or assume two adjacent sprites have the same owner.
    """
    options = {}
    if not icons:
        return options, {}
    layers, markers = [], []
    for entry in _layers(trace, draws, groups):
        (markers if entry[8] == _INVENTORY else layers).append(entry)
    keys = {p: tuple(sorted(k for k in icons if k.startswith(p))) for p in ("item-", "trinket-")}
    hashes = {p: {digest(icons[k]) for k in names} for p, names in keys.items()}
    for slot, (prefix, box) in _HUD.items():
        pair = _pair(layers, box, outlined=slot[0] == "pocket", split_plain=prefix == "trinket-")
        if pair and pair[2] == _STRIP and prefix == "trinket-":
            draw, = pair[0]
            tile = _STRIP_UV[next(t[9] for t in layers if t[0] == draw)]
            if f"trinket-20-tile{tile}" in keys[prefix]:
                options[draw] = {"draws": (draw,), "slot": slot, "keys": keys[prefix], "strip": tile}
        elif pair and pair[2] in hashes[prefix]:
            ids = pair[0]
            options[ids[0]] = {"draws": ids, "slot": slot, "keys": keys[prefix]}
    grid = _grid(layers, markers, hashes["item-"])
    for i, draw in grid.get("occupied", {}).items():
        options[draw] = {"slot": ("passive_items", f"passive_item_{i}"), "draws": (draw,),
                         "visible_grid": grid["visible_grid"], "grid_cells": grid["cells"],
                         "keys": keys["item-"]}
    return options, grid


def hud_edits(trace, draws, groups, icons):
    """Return only the addressable icon edits; grid visibility still requires replay."""
    return hud_layers(trace, draws, groups, icons)[0]


def hud_addresses(trace, draws, groups, icons):
    """Index HUD edits by (draw, first triangle), including the measured shared batch.

    The four-quad case needs two independent edit anchors. The shadow is
    always the first two triangles of an edit; neither anchor can be applied
    to the entire draw. Keep ordinary draws on the existing layer path.
    """
    layers, grid = hud_layers(trace, draws, groups, icons)
    addresses = {(n, 0): layer for n, layer in layers.items()}
    if not icons or len(draws) != 28 or draws[26]["triangles"] != 8 or layers or grid:
        return addresses, grid
    batch = [entry for entry in _layers(trace, draws, groups) if entry[0] == 26]
    slots = (("held_trinkets", "trinket_1"), ("held_trinkets", "trinket_0"))
    keys = tuple(sorted(k for k in icons if k.startswith("trinket-")))
    if (len(batch) != 4 or batch[0][8] not in {digest(icons[k]) for k in keys}
            or any(entry[6:] != batch[0][6:] for entry in batch)):
        return {}, grid
    for i, slot in enumerate(slots):
        box = _HUD[slot][1]
        for j, (rect, color) in enumerate(((_shift(box, 4, 4), _SHADOW), (box, _WHITE))):
            index = 2 * i + j
            if batch[index][1:6] != (index, 4, rect, SPRITE_SHADER, color):
                return {}, grid
        first = i * 4
        addresses[26, first] = {"draws": (26,), "slot": slot, "keys": keys, "pair_first": first}
    # Both edits share a single shader, sampler and four-quad vertex buffer.
    # Check the entire draw before offering either anchor to the renderer.
    try:
        trinket_phase(trace, draws, addresses[26, 0])
    except ValueError:
        return {}, grid
    return addresses, grid


def edit_quads(draws, layer):
    """Enumerate exactly the two-triangle quads controlled by one HUD edit."""
    if "pair_first" in layer:
        draw, = layer["draws"]
        first = layer["pair_first"]
        if type(first) is not int or first not in (0, 4) or draws[draw]["triangles"] != 8:
            raise ValueError("invalid shared trinket span")
        return ((draw, first), (draw, first + 2))
    return tuple((n, i) for n in layer["draws"] for i in range(0, draws[n]["triangles"], 2))


def trinket_phase(trace, draws, pair):
    """Verify the shader inputs for a previously isolated shadow/face pair.

    A regular pair has no glint (``None``). A gold draw has a single measured
    phase, including the valid value zero. The phase alone gives no label.
    """
    targets = pair["draws"]
    shared = "pair_first" in pair
    if (len(targets) not in (1, 2) or targets != tuple(range(targets[0], targets[-1]+1))
            or "strip" in pair and len(targets) != 1
            or shared and ("strip" in pair or len(targets) != 1 or len(edit_quads(draws, pair)) != 2)):
        raise ValueError("unbound trinket draws")
    size = (128, 32) if "strip" in pair else (32, 32)
    x = 32 * pair.get("strip", 0)
    uv = atlas_quad(size, (x, 0, x+32, 32))
    state, programs, uniforms = (), {}, {}
    phase, number, seen = None, -1, []
    for kind, data in records(trace):
        if kind == "program":
            pid, shaders, attributes = data
            programs[pid] = (tuple(digest(raw) for _, raw in shaders), {a: i for i, a in attributes})
        elif kind == "state":
            state, uniforms = data, {}
        elif kind == "uniform":
            pid, typ, name, raw = data
            if (pid, name) in uniforms:
                raise ValueError("duplicate trinket uniform")
            uniforms[pid, name] = (typ, raw)
        elif kind == "draw":
            number += 1
            if number not in targets:
                continue
            seen.append(number)
            pid, count, arrays = data
            shader, slots = programs[pid]
            gold = len(targets) == 2 and number == targets[1] and shader == GOLD_SHADERS
            tex = draws[number]["samplers"]["0"]["texture"]
            transform = uniforms.get((pid, b"Transform"))
            sampler = uniforms.get((pid, b"Texture0"))
            colors = ((_SHADOW + _WHITE) * (2 if shared else 1) if len(targets) == 1
                      else _SHADOW if number == targets[0] else _WHITE)
            if (shader != (GOLD_SHADERS if gold else SPRITE_SHADER) or count != (24 if shared else 12 // len(targets))
                    or shared and (slots.get(b"TexCoord") != 2 or slots.get(b"TextureSize") != 5
                                   or pid != draws[number]["program"])
                    or state != (draws[number]["target"], 1, *FLOOR_VIEWPORT, 1, 771, 1, 771,
                                 1028, 516, 516, 1, 1, 1, 1, 1)
                    or len(uniforms) != 2 or not sampler or sampler[0] != 0x8B5E
                    or struct.unpack_from("<II", sampler[1]) != (0, tex)
                    or not transform or transform[0] != 0x8B5C
                    or struct.unpack("<16f", transform[1]) != FLOOR_ROOM_TRANSFORM
                    or arrays.get(slots.get(b"Color")) != (4, 0x1406, 0, colors)
                    or arrays.get(slots.get(b"TexCoord")) != (2, 0x1406, 0, uv * (count // 6))):
                raise ValueError("unverified trinket shader, sampler or blend")
            if gold:
                colorize = arrays.get(slots.get(b"ColorizeIn"))
                if not colorize or len(colorize[-1]) != 16 * count:
                    raise ValueError("missing trinket phase")
                phase = struct.unpack_from("<f", colorize[-1], 12)[0]
                if not 0 <= phase < 1 or not (phase * 256).is_integer():
                    raise ValueError("invalid gold phase")
            for name, values in ((b"ColorizeIn", (0, 0, 0, phase if gold else 0)),
                                 (b"ColorOffsetIn", (0, 0, 0)), (b"PixelationAmount", (0,)),
                                 (b"ClipPlane", (0, 0, 0)), (b"TextureSize", size)):
                raw = struct.pack(f"<{len(values)}f", *values) * count
                if arrays.get(slots.get(name)) != (len(values), 0x1406, 0, raw):
                    raise ValueError("unsupported trinket shader parameter")
    if tuple(seen) != targets:
        raise ValueError("incomplete trinket draw inventory")
    return phase


def _world_quads(trace, draws, wanted, water):
    """Select whole upright or reflected icon quads with one actual sampler."""
    programs, textures, uniforms = {}, {}, {}
    state, number = (), -1
    for kind, data in records(trace):
        if kind == "texture":
            textures[data[0]] = data[1:8]
        elif kind == "program":
            pid, shaders, attrs = data
            if tuple(stage for stage, _ in shaders) == (0x8B31, 0x8B30):
                programs[pid] = tuple(digest(raw) for _, raw in shaders), {name: k for k, name in attrs}
        elif kind == "state":
            state, uniforms = data, {}
        elif kind == "uniform":
            pid, typ, name, raw = data
            if (pid, name) in uniforms:
                raise ValueError("duplicate icon uniform")
            uniforms[pid, name] = (typ, raw)
        elif kind == "draw":
            number += 1
            if number not in wanted:
                continue
            pid, count, arrays = data
            entry = draws[number]
            if (count != 6 or entry["triangles"] != 2 or entry["samplers"].keys() != {"0"}
                    or pid not in programs or not state or state[0] != entry["target"] or not state[0]):
                continue
            texture = entry["samplers"]["0"]["texture"]
            sampler = uniforms.get((pid, b"Texture0"))
            transform = uniforms.get((pid, b"Transform"))
            if (textures.get(texture) != _SAMPLER or not sampler or sampler[0] != 0x8B5E
                    or struct.unpack_from("<II", sampler[1]) != (0, texture)
                    or not transform or transform[0] != 0x8B5C):
                continue
            off = bool(water and number < water["draw"] and state[0] == water["source"])
            if water and not off and (number <= water["draw"] or state[0] != water["target"]):
                continue
            viewport = FLOOR_OFFSCREEN if off else FLOOR_VIEWPORT
            matrix = FLOOR_OFFSCREEN_TRANSFORM if off else FLOOR_ROOM_TRANSFORM
            if (state[1:17] != (1, *viewport, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1)
                    or struct.unpack("<16f", transform[1]) != matrix):
                continue
            shader, attrs = programs[pid]
            positions = arrays.get(attrs.get(b"Position"))
            rects = rectangles(positions, 3, (2, 2))
            color = arrays.get(attrs.get(b"Color"))
            uv = arrays.get(attrs.get(b"TexCoord"))
            if (shader not in (SPRITE_SHADER, GOLD_SHADERS) or len(rects) != 1
                    or color != (4, 0x1406, 0, _GREY if off else _WHITE)
                    or not uv or uv[:3] != (2, 0x1406, 0)):
                continue
            depth = {p[2] for p in struct.iter_unpack("<3f", positions[3])}
            top, bottom = (1, 0) if off else (0, 1)
            if (len(depth) != 1 or not isfinite(depth.pop())
                    or uv[3] != struct.pack("<12f", 0, top, 0, bottom, 1, top, 1, top, 0, bottom, 1, bottom)):
                continue
            yield number, (off, texture, shader, tuple(n / 2 for n in rects[0]))


def _mirror(entity, reflection, direct, transfer):
    # Positions are rounded independently in the two viewports: the
    # offscreen surface is sampled once per logical pixel, the main at 2x.
    x, y = entity.get("screen_x"), entity.get("screen_y")
    if any(type(n) not in (int, float) or not isfinite(n) for n in (x, y)):
        return False
    if (not reflection[0] or direct[0] or reflection[1:3] != direct[1:3]
            or direct[2] != SPRITE_SHADER):
        return False
    dx, dy = transfer["offset"]
    l, t, r, b = reflection[3]
    left, top, right, bottom = direct[3]
    return (abs((left + right) / 2 - x) <= 0.501
            and abs(l + dx - left) <= 0.501 and abs(r + dx - right) <= 0.501
            and abs(t + dy + bottom - 2*y) <= 0.501 and abs(b + dy + top - 2*y) <= 0.501)


def pickup_edits(trace, draws, groups, observations, icons, *, floor=None):
    """Bind each candidate to its direct draw and every verified water projection.

    Callers verify the complete source ranges against the stream first. No
    hidden item ID participates in matching. A question mark, split batch,
    missing layer or unexplained additional pass yields no edit.
    """
    if not icons:
        return {}
    if floor is None:
        from ..room.floor import inspect_floor
        floor = inspect_floor(trace, draws, observations)
    if floor["status"] != "matched":
        return {}
    water = floor.get("water_transfer")
    entities = {e["source"]: e for e in observations["entities"] if e.get("type") == 5}
    keys = {p: tuple(sorted(k for k in icons if k.startswith(p))) for p in ("item-", "trinket-")}
    hashes = {p: {digest(icons[k]) for k in names} for p, names in keys.items()}
    pending, wanted = [], set()
    for group in groups:
        entry = entities.get(group["source"], {})
        prefix = {100: "item-", 350: "trinket-"}.get(entry.get("variant"))
        if not prefix:
            continue
        hits = [r for r in group["ranges"]
                if any(s["rgba_sha256"] in hashes[prefix]
                       for s in draws[r["draw"]]["samplers"].values())]
        if (len(hits) != (2 if water else 1)
                or any(r["first"] != 0 or r["count"] != 2 for r in hits)):
            continue
        ids = tuple(sorted(r["draw"] for r in hits))
        wanted.update(ids)
        pending.append((entry, prefix, ids))
    if not pending:
        return {}
    quads = dict(_world_quads(trace, draws, wanted, water))
    edits = {}
    for entry, prefix, ids in pending:
        if (not quads.keys() >= set(ids)
                or water and not _mirror(entry, quads[ids[0]], quads[ids[1]], water)):
            continue
        edits[ids[-1]] = {"draws": ids, "keys": keys[prefix]}
    return edits

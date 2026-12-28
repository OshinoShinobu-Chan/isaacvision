"""Address an exact pair of recorded triangles within an immutable sprite atlas."""

import struct

# FUN_00904610, Idle layer 0 of the DLC3 upload. These are rendered
# alternatives, not the underlying combinations of inventory flags.
_PICKUPS = "b80a6160aff4d0618bf7780099c1856795f33cb754ea4fdd5c4923f8a7a30c18"
_SHAPES = {1: (16, 0), 2: (0, 16), 3: (16, 16), 6: (48, 16), 14: (96, 16)}
RESOURCE_FRAMES = {"keys": (1, 3), "bombs": (2, 6, 14)}


def atlas_quad(size, box):
    width, height = size
    x, y, r, b = box
    if not (0 <= x < r <= width <= 4096 and 0 <= y < b <= height <= 4096):
        raise ValueError("atlas rectangle outside texture")
    x, y, r, b = x / width, y / height, r / width, b / height
    return struct.pack("<12f", x, y, x, b, r, y, r, y, x, b, r, b)


def _recorded_quad(expected, bits):
    # Nonnegative IEEE-754 binary32 bit patterns have the same order as
    # their numeric values. The bound also rejects NaN, infinity and -0.
    x, y, r, b = bits
    words = (x, y, x, b, r, y, r, y, x, b, r, b)
    if (not (0 <= x < r <= 0x3f800000 and 0 <= y < b <= 0x3f800000)
            or any(abs(a - e) > 1 for a, e in zip(words, struct.unpack("<12I", expected), strict=True))):
        raise ValueError("recorded UV outside atlas crop")
    return struct.pack("<12I", *words)


def recorded_corners(size, crop, raw):
    """Return original binary32 corners only for two exact rectangular triangles.

    ANM2 interpolation can move a crop edge by one ULP. The three copies
    of each coordinate must still be byte-identical, even for shared edges.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != 48:
        raise ValueError("invalid recorded UV bytes")
    words = struct.unpack("<12I", raw)
    bits = [words[0], words[1], words[4], words[3]]
    if raw != _recorded_quad(atlas_quad(size, crop), bits):
        raise ValueError("distorted recorded atlas quad")
    return bits


def uv_edit(request):
    """Validate a renderer request and bind its original and replacement UVs."""
    keys = {"uv": 3, "size": 2, "original": 4, "replacement": 4}
    if type(request) is dict and "uv_bits" in request:
        keys["uv_bits"] = 4
    if (type(request) is not dict or request.keys() != keys.keys()
            or any(type(request[k]) is not list or len(request[k]) != count
                   or any(type(n) is not int for n in request[k]) for k, count in keys.items())):
        raise ValueError("invalid atlas request")
    draw, first, slot = request["uv"]
    before, after = request["original"], request["replacement"]
    if (not 0 <= draw < 8192 or not 0 <= first < 65536 or first % 2 or not 0 <= slot < 16
            or any(before[i+2] - before[i] != after[i+2] - after[i] for i in range(2))):
        raise ValueError("invalid atlas selection or mismatched tile sizes")
    original = atlas_quad(request["size"], before)
    if "uv_bits" in request:
        original = _recorded_quad(original, request["uv_bits"])
    replacement = original if before == after else atlas_quad(request["size"], after)
    return draw, first, slot, original, replacement


def edited_arrays(arrays, vertices, edit):
    """Apply one UV-only edit to a private copy, preserving adjacent quads."""
    _, first, slot, before, after = edit
    data = arrays.get(slot)
    offset = 24 * first
    if (not data or data[:3] != (2, 0x1406, 0) or len(data[3]) != vertices * 8
            or data[3][offset:offset+48] != before):
        raise ValueError("atlas edit does not match the recorded quad")
    changed = data[3][:offset] + after + data[3][offset+48:]
    return {**arrays, slot: (*data[:3], changed)}


def resource_edits(trace, draws):
    """Advertise only exact, isolated HUD texture coordinates for comparison.

    Slot, projection, palette, coverage and final pixels are checked separately
    by the resource rule. A matching upload by itself never supplies a label.
    """
    from ..capture.graphics import records
    from ..io import digest
    from .materials import SPRITE_SHADER

    allowed = {n for n, draw in enumerate(draws)
               if draw.get("triangles") == 2 and draw["samplers"].keys() == {"0"}
               and draw["samplers"]["0"].get("rgba_sha256") == _PICKUPS}
    if not allowed:
        return {}
    boxes = {n: [x, y, x+16, y+16] for n, (x, y) in _SHAPES.items()}
    size = [128, 128]
    known = {atlas_quad(size, box): frame for frame, box in boxes.items()}
    programs, sheets, result = {}, set(), {}
    number = -1
    for kind, args in records(trace):
        if kind == "texture" and args[1:8] == (128, 128, 6408, 9728, 9728, 33071, 33071):
            sheets.add(args[0])
        if kind == "program":
            pid, stages, attrs = args
            slots = [i for i, name in attrs if name == b"TexCoord"]
            if (len(slots) == 1 and tuple(k for k, _ in stages) == (35633, 35632)
                    and tuple(digest(raw) for _, raw in stages) == SPRITE_SHADER):
                programs[pid] = slots[0]
        if kind != "draw":
            continue
        number += 1
        if number not in allowed or draws[number]["samplers"]["0"]["texture"] not in sheets:
            continue
        pid, vertices, arrays = args
        slot = programs.get(pid)
        uv = arrays.get(slot)
        if vertices != 6 or not uv or uv[:3] != (2, 0x1406, 0) or uv[3] not in known:
            continue
        frame = known[uv[3]]
        options = next(values for values in RESOURCE_FRAMES.values() if frame in values)
        result[number] = {
            f"resource-{n}": {"uv": [number, 0, slot], "size": size,
                              "original": boxes[frame], "replacement": boxes[n]}
            for n in options
        }
    return result

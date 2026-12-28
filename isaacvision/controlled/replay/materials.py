"""Identify texture inputs and their producers without assigning gameplay semantics."""

import struct
from collections import Counter

from ..capture.graphics import records
from ..io import digest

# Built-in untextured and textured programs observed in this build. Always
# compare both stages; a compatible vertex layout is not sufficient.
SOLID_SHADER = ("f984e1db80ea9112aff497f26905ef753d51e323b80aa26f404cc2abaf8d0a71",
          "92a608ed0c95a32f3594906c1079bf77e6ffc03ef10273ba78229e6e57470ad3")
SURFACE_SHADER = ("50729861ff942552b9ed9f66f1a7a846385b8ec8893e5e46a4994cf0ae1c197d",
            "28aa5a0d11fc1b820bc587e71801ae40401883c36ec3630ae5476d67167ef20c")
SPRITE_SHADER = ("fa8bb8488ef9368fbc683f83155c60fa45d3c6d22817835bb0b2eab6062f9a09",
           "23d172985beb95687d968a4dc4780e074d5a2fe1e6d2b082651b56aaa10e5d47")
_MINIMAP_CROPS = ((6, 6, 55, 49), (6, 9, 55, 52))


def rectangles(data, dim, scale):
    """Recognize the pinned axis-aligned two-triangle layout only."""
    if not data or data[:3] != (dim, 0x1406, 0) or len(data[3]) % (dim * 24):
        return []
    vertices = []
    for x, y, *_ in struct.iter_unpack(f"<{dim}f", data[3]):
        x, y = x * scale[0], y * scale[1]
        # One ten-thousandth of a texel for float32 UV quantization at 1024.
        if (not (-16384 <= x <= 16384 and -16384 <= y <= 16384)
                or abs(x - round(x)) > 1e-4 or abs(y - round(y)) > 1e-4):
            return []
        vertices.append((round(x), round(y)))
    result = []
    for i in range(0, len(vertices), 6):
        (x, y), (r, b) = vertices[i], vertices[i+5]
        if (r <= x or b <= y or vertices[i:i+6] !=
                [(x, y), (x, b), (r, y), (r, y), (x, b), (r, b)]):
            return []
        result.append((x, y, r, b))
    return result


def _surface_kind(shader, attrs, arrays, size, previous, floor, number):
    # A cached surface is captured as an immutable input. Naming its likely
    # function does not reconstruct its internal layers or certify them.
    xy = rectangles(arrays.get(attrs.get(b"Position")), 3, (2, 2))
    uv = rectangles(arrays.get(attrs.get(b"TexCoord")), 2, size)
    if not xy or len(xy) != len(uv):
        return "unmapped"
    # FUN_008e4f90, 008e5e50: 61x54 small-map canvas (padded to 64x64),
    # cropped 49x43 around its pan center; only measured 480p-v1 crops.
    if (shader == SURFACE_SHADER and size == (64, 64) and previous == ["gfx/ui/minimap1.png"]
            and xy == [(698, 36, 796, 122)]
            and len(uv) == 1 and uv[0] in _MINIMAP_CROPS):
        return "minimap_surface_candidate"
    if shader == SPRITE_SHADER and size == (1024, 512):
        if floor.get("status") == "matched" and number == floor.get("draw"):
            return "floor_surface"
        # FUN_0088cdb0, 0089a080: wall strips in a 780x468 surface, each
        # 52 texels wide or high. A room may repeat them in a water pass.
        if all(0 <= u < w <= 780 and 0 <= v < h <= 468 and 52 in (w-u, h-v)
               and (r-x, b-y) == (2*(w-u), 2*(h-v))
               for (x, y, r, b), (u, v, w, h) in zip(xy, uv, strict=True)):
            return "wall_surface_candidate"
    return "unmapped"


def material_report(trace: bytes, draws: list, uploads: dict, floor: dict) -> dict:
    """Trace each sampler to exact upload aliases, a prior target, or an explicit gap.

    The caller verifies ``draws`` against the complete IVG1 stream before
    using this diagnostic. A target reference names the most recent producer
    and clear generation; it never inherits a sampled object's identity.
    """
    programs, targets = {}, {}
    target, previous = None, []
    entries, counts = [], Counter()
    for kind, data in records(trace):
        if kind == "program":
            pid, stages, attrs = data
            programs[pid] = tuple(digest(raw) for _, raw in stages), {v: i for i, v in attrs}
        elif kind == "state":
            target = data[0]
        elif kind == "clear" and data[0] & 0x4000:
            generation = targets.get(target, (0, None))[0] + 1
            targets[target] = generation, None
        elif kind == "draw":
            number = len(entries)
            pid, _, arrays = data
            shader, attrs = programs[pid]
            draw = draws[number]
            if draw["target"] != target or target not in targets or pid != draw["program"]:
                raise ValueError("inconsistent draw target or program")
            sources = []
            for unit, texture in sorted(draw["samplers"].items()):
                key = texture["texture"]
                sha = texture["rgba_sha256"]
                size = texture["width"], texture["height"]
                paths = uploads.get((*size, sha), []) if sha else []
                record = {"unit": unit, "paths": paths}
                if sha is None:
                    if key not in targets or key == target:
                        raise ValueError("uninitialized or recursive render surface")
                    generation, producer = targets[key]
                    record.update(kind="render_target", generation=generation, last_draw=producer)
                elif paths:
                    record["kind"] = "upload"
                else:
                    record["kind"] = _surface_kind(shader, attrs, arrays, size, previous, floor, number)
                sources.append(record)
            if not sources:
                sources.append({"kind": "solid" if shader == SOLID_SHADER else "unmapped", "paths": []})
            counts.update(source["kind"] for source in sources)
            previous = sources[0]["paths"] if len(sources) == 1 else []
            entries.append(sources)
            targets[target] = targets[target][0], number
    if len(entries) != len(draws):
        raise ValueError("incomplete draw inventory")
    return {"draws": entries, "counts": dict(counts)}

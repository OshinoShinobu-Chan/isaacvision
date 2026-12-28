"""Bounded color substitutions on the measured bloodpool sprite batch.

The edit changes Color and ColorOffsetIn for six vertices. It preserves all
other attributes, including the zero-weight source marker and the neighbour's
depth. The palette keys identify render operations, never gameplay effects.
"""

from __future__ import annotations

import struct

# Exact little-endian f32 attributes (RGBA, RGB offset) recorded on the
# unmodified v1.7.9b shader. Decimal round-trips can change a rendered byte.
_PALETTE = (
    "650f3a3f650f3a3f650f3a3fcdcc4c3f000000000000000000000000",
    "00000000650f3a3f650f3a3fcdcc4c3f00000000dddcdc3e00000000",
    "000000000000000000000000cdcc4c3feceb6b3feceb6b3f00000000",
    "000000000000000000000000cdcc4c3ff6f5753ff6f5753ff6f5753f",
    "000000000000000000000000cdcc4c3fa0a0203da0a0203da0a0203d",
    "000000000000000000000000cdcc4c3fa7a6263fd2d0d03ea5a4243e",
    "000000000000000000000000cdcc4c3f9a99193fcdcccc3e00000000",
    "0000000000000000000000000000803f0000803f0000803f0000803f",
    "0000000000000000000000000000803fa1a0a03ca1a0a03ca1a0a03c",
    "0000803f0000803f0000803f0000803f000000000000000000000000",
    "000000000000803f0000803f0000803f000000008382023f00000000",
    "0000000000000000000000000000803f8887073fa6a5253fcac9493f",
    "0000000000000000000000000000803f9a99193fcdcccc3e00000000",
)
_DATA = {f"pool-{n}": bytes.fromhex(raw) for n, raw in enumerate(_PALETTE)}
_KEYS = {data: key for key, data in _DATA.items()}
POOL_KEYS = tuple(_DATA)
_UPLOAD = "0898d50dcbf8348e620a5916a132ed166c91e94faf34c3f170aadc0999d3fdbc"
# All producers, transfers and the final copy are bound. Only these two
# constant attributes of draw 5 are independently checked and normalized.
_LAYOUTS = {
    "0e98adad29f4ff849169ae227381cf4f1e68d994a94a2fafa9231544dad4457a": (54,),
    "ab350a4332289e737a2999ea57454833c232cf58b89c51a48c6f041c107327f0": (64,),
    "69a28d33a09f84adf08cd6b1dcada78568699d0efe395271338ba29a3eedec72": (54, 54),
}


def pool_edit(request):
    """Parse one private renderer command, without allowing arbitrary floats."""
    values = request.get("pool") if type(request) is dict else None
    if (type(values) is not list or len(values) != 4 or request.keys() != {"pool"}
            or type(values[0]) is not int or values[0] != 5
            or type(values[1]) is not int or values[1] not in (0, 2)
            or any(type(key) is not str or key not in _DATA for key in values[2:])):
        raise ValueError("invalid pool palette edit")
    return tuple(values)


def _quad(arrays, vertices, first):
    if vertices not in (6, 12) or first * 3 + 6 > vertices:
        raise ValueError("missing pool quad")
    value = bytearray()
    for slot, width in ((1, 4), (4, 3)):
        data = arrays.get(slot)
        stride = 4 * width
        if not data or data[:3] != (width, 0x1406, 0) or len(data[3]) != vertices * stride:
            raise ValueError("invalid pool color attribute")
        start = first * 3 * stride
        pixel = data[3][start:start + stride]
        if data[3][start:start + 6 * stride] != pixel * 6:
            raise ValueError("nonconstant pool color attribute")
        value.extend(pixel)
    return _KEYS.get(bytes(value))


def measured_pool_colors(samplers, slots, arrays, vertices):
    """Identify the measured pool upload and reject altered color attributes."""
    tex = samplers.get("0", {})
    if tex.get("rgba_sha256") != _UPLOAD:
        return False
    if (samplers.keys() != {"0"} or (tex.get("width"), tex.get("height")) != (512, 256)
            or slots.get(b"Color") != 1 or slots.get(b"ColorOffsetIn") != 4
            or vertices not in (6, 12) or any(_quad(arrays, vertices, i * 2) is None
                                               for i in range(vertices // 6))):
        raise ValueError("unverified pool color")
    return True


def edited_pool(arrays, vertices, edit):
    """Verify the original attributes and change one independent triangle pair."""
    _, first, original, candidate = edit
    if _quad(arrays, vertices, first) != original:
        raise ValueError("pool edit does not match the recorded quad")
    result = dict(arrays)
    raw = _DATA[candidate]
    for slot, pixel in ((1, raw[:16]), (4, raw[16:])):
        data = arrays[slot]
        start = first * 3 * len(pixel)
        result[slot] = (*data[:3], data[3][:start] + pixel * 6 + data[3][start + 6 * len(pixel):])
    return result


def _lower_pool(trace, draws, groups):
    """Bind the exact tint, including the no-shot photo at the same position."""
    from ..capture.segment import draw_groups
    from ..io import canonical, digest
    from ..replay.draw_templates import draw_signatures
    from ..replay.ownership import primitive_groups
    from . import effect_stacks

    if len(draws) == 27:
        volley = effect_stacks.lookup(trace, draws)
        if volley is None or volley.lane != "creeps":
            return ()
        count = volley.shots
    else:
        if (digest(canonical(draw_signatures(trace, draws))) != effect_stacks.POOL_CONTROL
                or canonical(draws) != canonical(draw_groups(trace))):
            return ()
        count = 0
    # Include all the additional tagged quads. A source shared with a shot
    # or a second owner of draw 5 makes this group inventory unusable.
    expected = primitive_groups(trace, [{"source": i} for i in range(1, count + 3)])
    if canonical(groups) != canonical(expected):
        return ()
    return ((54, "pool-0"),)


def pool_batch(trace, draws, groups):
    """Return ordered (size, original) pairs only for an entirely bound stack."""
    from ..io import canonical, digest
    from ..replay.draw_templates import draw_signatures
    from ..replay.ownership import spans

    if len(draws) not in (26, 27) or draws[5].get("triangles") not in (2, 4):
        return ()
    samplers = draws[5].get("samplers", {})
    tex = samplers.get("0", {})
    if (samplers.keys() != {"0"} or (tex.get("width"), tex.get("height"), tex.get("rgba_sha256"))
            != (512, 256, _UPLOAD)):
        return ()
    originals = []

    def checked(draw, vertices, arrays):
        if draw != 5:
            return vertices, arrays
        if vertices not in (6, 12):
            raise ValueError("unsupported pool batch size")
        for i in range(vertices // 6):
            originals.append(_quad(arrays, vertices, i * 2))
        return vertices, {i: (*a[:3], bytes(len(a[3]))) if i in (1, 4) else a
                          for i, a in arrays.items()}

    try:
        if len(draws) == 27:
            return _lower_pool(trace, draws, groups)
        sizes = _LAYOUTS.get(digest(canonical(draw_signatures(trace, draws, normalize=checked))))
        if not sizes:
            return _lower_pool(trace, draws, groups)
        if len(sizes) != len(originals) or None in originals:
            return ()
        # The verified stack also binds ColorizeIn=(137.125,source,.625,0).
        # Require the exact same source in the published inventory, once.
        found = {}
        for group in groups:
            ranges = spans(group)
            source = group["source"]
            if source not in (2, 3) and not any(n == 5 for n, _, _ in ranges):
                continue
            if (type(source) is not int or source not in (2, 3) or source in found
                    or group["id"] != f"entity-{source}"
                    or any(type(k) is not int for span in ranges for k in span)):
                return ()
            found[source] = ranges
        if found != {i + 2: ((5, i * 2, 2),) for i in range(len(sizes))}:
            return ()
        return tuple(zip(sizes, originals, strict=True))
    except (ValueError, KeyError, TypeError, struct.error):
        return ()


def pool_edits(trace, draws, groups):
    """Advertise the entire measured palette on each isolated, tagged pair."""
    return {(5, i * 2): {key: {"pool": [5, i * 2, original, key]} for key in POOL_KEYS}
            for i, (_, original) in enumerate(pool_batch(trace, draws, groups))}

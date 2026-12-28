"""Compare complete door poses, keeping equivalent animation keys together."""

import struct
from xml.etree import ElementTree

from ..effects import effect_stacks
from ..io import canonical, digest, read
from . import door_poses

# The two four-layer lower doors differ by one depth step.
_ARRAYS = frozenset((
    "d0e11c855ed1a85c3553ec7de6d5ce85586560e9ce163295710ab595b28fe6c3",
    "0720a862ed14054f89f82d05e329bfff213f26606940507ce18f0986e67009f0",
))
_DRAWS = frozenset((
    "2336f0459e8545f4badc0ee33a99fb1a052f58f11c78ffb843a702b8e175b967",
    "d015455a009cd943f5cd79ac13af7a775556963ca235bfb24698fef62c751c70",
))
# The three two-layer doors can move one draw and up to two depth steps
# when one or two floor effects precede the wall. An extra light draw on
# the separate lighting surface shifts the index without changing depth.
_OPEN = {
    0: (6, 5, "56ac5cf834bcb7a812063c8b6606a730a76eb3551582d2ea7508008467225311",
        "e7677baec74710cbbbf87ac60c0eb131d34fd0f7ccab1a98fcb5b90a6f02b5ce"),
    2: (7, 7, "0ed650f12d8b1ab44382d4eb47a5407a0045622b8843bccec2a10c42661a29fd",
        "c9fb477b0aa6506bc4cabd0676c8b537f3a7e54c314dad427f100f05a9eec50f"),
    3: (8, 9, "81528faff3c2c32576ad5752a7e60f0502ae214030ce3a1129fb6f39bec9c2be",
        "ad48f653ebb165863e2628130c90e068fa9924bb3ffdddbf54cfa3d874b4be29"),
}
# Unscaled first three XY vertices recorded for the same three slots with
# no shutters. A scaled quad cannot serve as the basis for the next edit.
_BASIS = {
    0: ((4.5000152587890625, 152.), (52.50001525878906, 152.), (4.5000152587890625, 88.)),
    2: ((422.5, 88.), (374.5, 88.), (422.5, 152.)),
    3: ((245.5, 251.), (245.5, 203.), (181.5, 251.)),
}
# A track key selects the ANM2 resource, not the geometric slot. In
# particular, the ordinary side doors share XY with the start-room curse
# and treasure doors. The draw signature includes the actual atlas upload.
# On draw 7 the measured depth step is 5 plus the number of decorations.
NORMAL = 3
_SINGLE = {
    0: (frozenset(((7, 6), (7, 7), (7, 8), (7, 10), (7, 12), (9, 10), (9, 19), (10, 15), (10, 26))),
        "ab2918d931ff5d08db116fee3e2403382cfff797605fb69a5e01f6139f7a5a4a", _OPEN[0][3]),
    1: (frozenset(((7, 9), (7, 11), (7, 12), (8, 8), (8, 17), (9, 19), (10, 21))),
        "dc94d6b7a494edf9396d92003cf0210063c34ea2f6fb3800bf122308d7e0ea98",
        "a10d166e99ba2fe4b14dc31bec50d3c765ce8160ee14b673578ef69865defe87"),
    2: (frozenset(((7, 11), (9, 20))),
        "aefabea1478b11d0fbd6fd652dd1fee392bf7a541e02a69f538eccecad880910", _OPEN[2][3]),
    3: (frozenset(((6, 5), (7, 6), (7, 9), (9, 18))), *_OPEN[3][2:]),
}
_SINGLE_DRAWS = frozenset(n for positions, _, _ in _SINGLE.values() for n, _ in positions)
_TRACKS = {
    0: ("04_selfsacrificeroomdoor", 62, "96dbce6995f491dac44a35fc7e2b09792491a883b34f57196af77e054aab1757",
        "8dd8716617ce419b7c73f167265bc689d86b4c0772b03119de73d05cd2fd45a5"),
    2: ("02_treasureroomdoor", 69, "2473d281a78e111d1fe3193882d4937e018f4b78805b6208aca594a4e5644405",
        "b7924bb7ce8f5ac249bda1d3a2658d144ed146adad25705100c77418e0b08a58"),
    3: ("01_normaldoor", 70, "16a2118f5e514073d34882de25a67e7b327e9fcfb9b310f98f41b16e42abfb43",
        "2d1b0d6d4248d3041c2074779221ec2e5946f16436532b31e30e15242f57362b"),
}
_FIELDS = ("XCrop", "YCrop", "Width", "Height", "XPosition", "YPosition",
           "XPivot", "YPivot", "XScale", "YScale", "AlphaTint")
_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 1))
KEYS = {slot: tuple(f"door-{i}" for i in range(spec[1])) for slot, spec in _TRACKS.items()}


def pose_groups(game, slot):
    """Group the verified tracks by identical ordered visible layers.

    The pinned tracks have no interpolation, rotation, root transform, color
    offsets, non-white RGB tint or second sheet. Alpha, pivot, scale and translation
    vary, including in poses whose crops are identical.
    """
    from .doors import at_frame

    name, count, track_sha, groups_sha = _TRACKS[slot]
    raw = read(game / f"resources/gfx/grid/door_{name}.anm2", 1 << 20)
    if digest(raw) != track_sha:
        raise ValueError("unverified door animation")
    root = ElementTree.fromstring(raw)
    forms = {}
    for animation in root.findall("./Animations/Animation"):
        tracks = animation.findall("./LayerAnimations/LayerAnimation")
        for i in range(int(animation.attrib["FrameNum"])):
            pose = []
            for layer in tracks:
                key = at_frame(layer, i)
                if key is not None:
                    pose.append((int(layer.attrib["LayerId"]), *(int(key.attrib[k]) for k in _FIELDS)))
            forms.setdefault(tuple(pose), []).append((animation.attrib["Name"], i))
    if len(forms) != count or digest(canonical(list(forms.items()))) != groups_sha:
        raise ValueError("incomplete or reordered door poses")
    groups = tuple((pose, tuple(keys)) for pose, keys in forms.items())
    # A single matching geometry is not necessarily a single state.
    # Retain the stable and transition keys, even at an animation endpoint.
    if (not {("Opened", 0), ("Close", 0), ("Close", 5)}.issubset(groups[0][1])
            or not {("Closed", 0), ("Open", 5), ("Break", 0)}.issubset(groups[1][1])):
        raise ValueError("missing door transition aliases")
    # All aliases of the seven other measured silhouettes must be interior
    # keys. This does not identify a direction, action or animation clock.
    ends = {a.attrib["Name"]: int(a.attrib["FrameNum"]) - 1 for a in root.findall("./Animations/Animation")}
    for index, key in enumerate((1, 2, 3, 4, 7, 8, 9), 2):
        aliases = groups[index][1]
        if (("Open", key) not in aliases
                or any(not 0 < frame < ends[name] for name, frame in aliases)):
            raise ValueError("unverified intermediate door pose")
    return groups


def _normalized(draw, arrays, *, extra_light=False, after_shutters=False):
    pos = arrays.get(0)
    if not pos or pos[:3] != (3, 0x1406, 0) or len(pos[3]) != 144:
        return {}, None
    points, z = zip(*struct.iter_unpack("<8sf", pos[3]), strict=True)
    depths = door_poses.DEPTHS
    step = next((i for i in range(len(depths) - 1)
                 if z == (depths[i],) * 6 + (depths[i + 1],) * 6), None)
    if step is None:
        return {}, None
    normalized = {**arrays, 0: (*pos[:3], b"".join(points))}
    appearance = _array_digest(normalized)
    candidates = {}
    for track, (first, base, signature, expected) in _OPEN.items():
        delta = draw - first, step - base
        allowed = (delta == (0, 2) if after_shutters else
                   delta in ((0, 0), (1, 1), (1, 2)) or extra_light and delta == (1, 0))
        if appearance == expected and allowed:
            candidates[signature] = track
    for positions, signature, expected in _SINGLE.values():
        if appearance == expected and (draw, step) in positions:
            candidates[signature] = NORMAL
    return candidates, normalized


def _array_digest(arrays):
    return digest(canonical([(i, *a[:3], digest(a[3])) for i, a in sorted(arrays.items())]))


def door_bindings(trace, draws):
    """Bind each eligible batch to its measured signature, resource and size."""
    from ..replay.draw_templates import draw_signatures

    if not (24 <= len(draws) <= 35 or len(draws) in (37, 38, 56)):
        return {}
    window = door_poses.window(trace, draws)
    if window is not None:
        return {n: (window.stack, slot, 8 if slot == window.slot else 4)
                for n, slot in enumerate(door_poses.SLOTS, 6)}
    tracks = {}
    extra_light = (len(draws) == 27 and draws[4]["target"] == draws[3]["target"] != draws[5]["target"]
                   and draws[4]["samplers"].get("0", {}).get("rgba_sha256")
                   == "c72a49809b2bbb1d8b76020e0e35dde0a75ecb2d735468831bf114c02fd3e882")
    if len(draws) == 28:
        volley = effect_stacks.lookup(trace, draws)
        extra_light = volley is not None and volley.lane == "indicator"

    def normalize(n, vertices, arrays):
        if n in _SINGLE_DRAWS and vertices == 12:
            choices, normalized = _normalized(n, arrays, extra_light=extra_light)
            if choices:
                tracks[n] = choices
                return vertices, normalized
        return vertices, arrays

    signatures = draw_signatures(trace, draws, normalize=normalize)
    result = {}
    for n in sorted(_SINGLE_DRAWS):
        if len(draws) in (32, 33) and n == 7 and signatures[n] in _DRAWS:
            track, count = NORMAL, 8
        elif signatures[n] in tracks.get(n, {}):
            track, count = tracks[n][signatures[n]], 4
        else:
            continue
        result[n] = signatures[n], track, count
    return result


def door_edits(trace, draws, groups):
    """Offer one joint edit per isolated, verified door batch."""
    from ..replay.ownership import spans

    result = {}
    for n, (_, track, count) in door_bindings(trace, draws).items():
        owners = [g for g in groups if any(r["draw"] == n for r in g["ranges"])]
        if (len(owners) == 1 and owners[0]["source"] is None
                and owners[0]["id"] == f"unresolved-{n}-0" and spans(owners[0]) == ((n, 0, count),)):
            result[n, 0] = {key: {"door": [n, track, i]} for i, key in enumerate(KEYS[track])}
    return result


def door_edit(request):
    """Parse a bounded, pose-only edit. Never accept supplied vertex data."""
    selection = request.get("door") if type(request) is dict else None
    if (type(selection) is not list or len(selection) != 3 or request.keys() != {"door"}
            or any(type(v) is not int for v in selection)):
        raise ValueError("invalid door edit")
    draw, track, index = selection
    if (track not in KEYS or not 0 <= index < len(KEYS[track])
            or not (_OPEN[track][0] <= draw <= _OPEN[track][0] + 1
                    or (track == NORMAL and draw in _SINGLE_DRAWS))):
        raise ValueError("invalid door selection")
    return draw, track, index


def edited_door(arrays, vertices, edit, *, signature=None):
    """Replace all layers in place without moving any other world primitive."""
    draw, track, pose = edit
    window = door_poses.lookup(signature)
    basis = None
    if window is not None:
        if track not in _OPEN or draw != _OPEN[track][0]:
            raise ValueError("door track does not match the measured window")
        if draw == window.draw:
            if vertices != 24 or _array_digest(arrays) != window.arrays:
                raise ValueError("unverified shutter arrays")
            original = (0, 1, 2, 3)
            basis = _BASIS[track]
        else:
            candidates, _ = _normalized(draw, arrays, after_shutters=draw > window.draw)
            if vertices != 12 or candidates.get(_OPEN[track][2]) != track:
                raise ValueError("unverified adjacent door arrays")
            original = (0, 3)
    elif vertices == 12 and _normalized(draw, arrays, extra_light=True)[0].get(signature) == track and track in KEYS:
        original = (0, 3)
    elif (vertices == 24 and (draw, track) == (7, NORMAL) and signature in _DRAWS
          and _array_digest(arrays) in _ARRAYS):
        original = (0, 1, 2, 3)
    else:
        raise ValueError("door pose does not match the recorded batch")
    # Preserve the original depth interval, including for scaled windows.
    start = struct.unpack_from("<f", arrays[0][3], 8)[0]
    a, b, c = basis or (struct.unpack_from("<2f", arrays[0][3], i * 12) for i in range(3))
    lower = a[0] > c[0] and a[1] > b[1]
    row_height = struct.unpack_from("<f", arrays[2][3], 12)[0]
    end = struct.unpack_from("<f", arrays[0][3], (len(original) - 1) * 72 + 8)[0]
    count = 6 * len(pose)
    position, color, uv = bytearray(), bytearray(), bytearray()
    for layer, x, y, w, h, tx, ty, px, py, sx, sy, alpha in pose:
        # Preserve both endpoints, inserting shutters between them and a
        # key halfway to the next draw. GL_GREATER on the 24-bit Z buffer
        # keeps the order strict even with two additional shutter layers.
        if layer in original:
            z = struct.unpack_from("<f", arrays[0][3], original.index(layer) * 72 + 8)[0]
        else:
            z = end - .005 if layer == 4 else start + layer * (end - start) / 3
        # FUN_0090b240 sets DAT_00bc7a4f. FUN_0095f990 then premultiplies
        # RGB by alpha. All three pinned tracks use a white RGB tint.
        color.extend(struct.pack("<4f", *([alpha / 255] * 4)) * 6)
        for u, v in _CORNERS:
            dx = (32 + tx + (u * w - px) * sx / 100) / 64
            dy = (42 + ty + (v * h - py) * sy / 100) / 48
            point = tuple(a[i] + dx * (c[i] - a[i]) + dy * (b[i] - a[i]) for i in (0, 1))
            # The measured lower-door quads snap both endpoints to the
            # physical pixel grid. Side doors retain their fractional XY.
            if lower:
                point = door_poses.snap(point)
            position.extend(struct.pack("<3f", *point, z))
            tex_v = (1 + v) * row_height if layer in (1, 2) and (y, h) == (48, 48) else (y + v * h) / 256
            uv.extend(struct.pack("<2f", (x + u * w) / 256, tex_v))
        # Preserve the measured f32 UV endpoints of unchanged layers,
        # including the 1-ULP vertical rounding of the 48-texel crop.
        if layer in original and (x, y, w, h) == (
                (64, 0, 64, 48), (0, 48, 64, 48), (64, 48, 64, 48), (0, 0, 64, 48))[layer]:
            offset = 48 * original.index(layer)
            uv[-48:] = arrays[2][3][offset:offset + 48]
    data = {0: bytes(position), 1: bytes(color), 2: bytes(uv)}
    # All other attributes are constant within each verified batch.
    return count, {i: (*a[:3], data[i] if i in data else a[3][:4 * a[0]] * count)
                   for i, a in arrays.items()}

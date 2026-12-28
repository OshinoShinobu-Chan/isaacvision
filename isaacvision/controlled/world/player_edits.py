"""Joint body/head controls for the two-quad player on the default atlas."""

import struct
from itertools import pairwise
from xml.etree import ElementTree

from ..io import canonical, digest, read
from ..room import door_poses

_ANM2 = "de46b04f2dc7a4a0dcb77f572918b96315552f523b7be185d3dad44bf8498414"
_POSES = "7ddc164717635797bca1012e13415b431e1b50aba2268db7410dde630d0c2919"
_ARRAYS = "1ea45e2ad1ebcaccee0ad4f1cd396714b244339b7bfe35b0d51ea5558e33ca20"
_DRAW = "06cb7eac102ba4d14d3345580625b822abeae5c9d96c34371d1c5a827e5af484"
_DRAW_BY_LENGTH = {25: 11, 26: 12, 30: 16}
_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 1))
KEYS = tuple(f"pose-{i}" for i in range(247))


def poses(game):
    """Enumerate the pinned Walk/Head combinations and joint Glitch tracks.

    These tracks share the two measured 32×32 projections, pivots and tint.
    Keep mirrored alternatives and visually equivalent tiles. This dictionary
    alone cannot certify a player's state or rule out other sprite layouts.
    """
    from ..room.doors import at_frame

    raw = read(game / "resources/gfx/001.000_player.anm2", 1 << 20)
    if digest(raw) != _ANM2:
        raise ValueError("unverified player animation")
    body, head, joint = set(), set(), set()
    for anim in ElementTree.fromstring(raw).findall("./Animations/Animation"):
        name = anim.attrib["Name"]
        if not (name.startswith(("Walk", "Head")) or name == "Glitch"):
            continue
        tracks = anim.findall("./LayerAnimations/LayerAnimation")
        for i in range(int(anim.attrib["FrameNum"])):
            pose = tuple((int(f.attrib["XCrop"]), int(f.attrib["YCrop"]), f.attrib["XScale"] == "-100")
                         for track in tracks if (f := at_frame(track, i)) is not None)
            if name == "Glitch":
                joint.add(pose)
            else:
                tile, = pose
                (body if name.startswith("Walk") else head).add(tile)
    result = tuple(sorted(joint | {(b, h) for b in body for h in head}))
    if len(result) != len(KEYS) or digest(canonical(result)) != _POSES:
        raise ValueError("incomplete player poses")
    return result


def _depths():
    # Reproduce the f32 decrement at every step, including both quads.
    z = [-1.]
    for _ in range(142):
        z.append(struct.unpack("<f", struct.pack("<f", z[-1] - .01))[0])
    return {11: {z[13]: z[14]}, 12: dict(pairwise(z[14:])), 16: {z[21]: z[22]}}


_DEPTHS = _depths()


def _normalized(draw, vertices, arrays, *, shutters=False):
    pos = arrays.get(0)
    if vertices != 12 or not pos or pos[:3] != (3, 0x1406, 0) or len(pos[3]) != 144:
        return None
    points, z = zip(*struct.iter_unpack("<8sf", pos[3]), strict=True)
    if shutters:
        if draw != 11 or z[0] != door_poses.DEPTHS[15]:
            return None
        following = door_poses.DEPTHS[16]
    else:
        following = _DEPTHS[draw].get(z[0])
    if following is None or z != (z[0],) * 6 + (following,) * 6:
        return None
    return {**arrays, 0: (*pos[:3], b"".join(points))}


def player_binding(trace, draws):
    """Return the verified pair address and whether it follows two extra door layers."""
    from ..replay.draw_templates import draw_signatures

    draw = _DRAW_BY_LENGTH.get(len(draws))
    if draw is None or draws[draw].get("triangles") != 4:
        return None
    shutters = draw == 11 and any(draws[n]["triangles"] == 8 for n in (6, 7, 8))
    # Bind the entire unmodified stream before allowing any depth shift.
    if shutters and door_poses.window(trace, draws) is None:
        return None

    def normalize(n, vertices, arrays):
        if n == draw:
            arrays = _normalized(n, vertices, arrays, shutters=shutters) or arrays
        return vertices, arrays

    if draw_signatures(trace, draws, normalize=normalize)[draw] != _DRAW:
        return None
    return draw, shutters


def player_edits(trace, draws, groups):
    """Bind the joint edit only to the first primitive of the isolated pair."""
    from ..replay.ownership import spans

    binding = player_binding(trace, draws)
    if binding is None:
        return {}
    draw, _ = binding
    owners = [g for g in groups if any(r["draw"] == draw for r in g["ranges"])]
    if (len(owners) != 1 or owners[0]["id"] != "entity-1" or type(owners[0]["source"]) is not int
            or owners[0]["source"] != 1 or spans(owners[0]) != ((draw, 0, 4),)):
        return {}
    return {(draw, 0): {key: {"pose": [draw, i]} for i, key in enumerate(KEYS)}}


def pose_edit(request):
    """Decode a local atlas selection without accepting coordinates or pixels."""
    pair = request.get("pose") if type(request) is dict else None
    if (type(pair) is not list or len(pair) != 2 or request.keys() != {"pose"}
            or any(type(v) is not int for v in pair) or pair[0] not in _DEPTHS
            or not 0 <= pair[1] < len(KEYS)):
        raise ValueError("invalid player pose edit")
    return tuple(pair)


def edited_player(arrays, vertices, edit, *, shutters=False):
    """Change only the two sets of UVs, reflecting around the central pivot."""
    draw, pose = edit
    original = _normalized(draw, vertices, arrays, shutters=shutters)
    if not original or digest(canonical([
            (i, *a[:3], digest(a[3])) for i, a in sorted(original.items())])) != _ARRAYS:
        raise ValueError("player pose does not match the recorded batch")
    uv = b"".join(struct.pack("<2f", (x + 32 * (u ^ mirror)) / 512, (y + 32 * v) / 512)
                  for x, y, mirror in pose for u, v in _CORNERS)
    return {**arrays, 2: (*arrays[2][:3], uv)}

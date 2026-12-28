"""Replace the complete measured dice-floor sprite with one of six ANM2 forms.

The upload, shader, render state and every vertex of the original must agree.
These are comparisons of appearances only. The same sprite can also be
spawned in an ordinary room, so it cannot certify a room type or trigger.
"""

import struct
from xml.etree import ElementTree

from ..io import digest, read
from ..replay.atlas_edits import atlas_quad
from ..replay.draw_templates import draw_signatures
from ..replay.ownership import spans
from . import door_poses, doors

DRAW = 6
KEYS = tuple(f"dice-{n}" for n in range(1, 7))
_UPLOAD = "585627b5a50b45246477037193dba26565ff54bb73cecdd9eba3345621ce4d62"
_STATE = "6b591d1b357bdb0f8fc2bfe4ebf90a899fa234384792040078c5496602e7c193"
_TRACK = "e8ae50415f699f25d7de47f1c691e0f0cc3b6ec831277f2ef86006f98cc68a75"
# Ordered XY and UV of every visible layer, independently measured in the
# original and forced-spawn controls. Some of the Info tracks are hidden.
_SHAPES = (
    "76237a6ea84f6b5bab897c010be160d7b206483f58129a816adb7978b8a561b5",
    "333fe31b5d314b8fce65d824c73725c3097fd667f6a4dc27d3d6191dfabf7869",
    "fd26bcdf146954814290e9cc3f8a1ff17696ed58862b6a1f524728a2b2d6aab6",
    "5c491aceac5533da6e2c1ce1f5a871cea2aa86cd268183e79f6f9daea9ea0435",
    "c33ba287046b9c84482cef016b96893f084800db18b97b35dd929157a4759ec2",
    "d3290feeb1bd2d5646504a70d6278527c0ca4cba37e6c9d8208a94014553572f",
)
_CONSTANTS = {1: (1.,) * 4, 4: (0.,) * 3, 5: (256., 256.), 6: (0.,), 7: (0.,) * 3}


def forms(game):
    """Rebuild the complete unmodified visible tracks at the measured anchor."""
    raw = read(game / "resources/gfx/1000.076_dice floor.anm2", 1 << 20)
    if digest(raw) != _TRACK:
        raise ValueError("unverified dice floor animation")
    result = []
    for number, phase in enumerate(ElementTree.fromstring(raw).findall("./Animations/Animation"), 1):
        xy, uv = bytearray(), bytearray()
        layers = []
        for track in phase.findall("./LayerAnimations/LayerAnimation"):
            key = doors.at_frame(track, 0)
            if key is None:
                continue
            layers.append(int(track.attrib["LayerId"]))
            crop, corners = doors.door_layer(key, (213.5, 120.), 1)
            uv.extend(atlas_quad((256, 256), crop))
            for vertex in (0, 1, 2, 2, 1, 3):
                xy.extend(struct.pack("<2f", *corners[vertex]))
        if (phase.get("Name") != str(number) or phase.get("FrameNum") != "1"
                or layers[:number+1] != list(range(number+1))):
            raise ValueError("incomplete dice floor tracks")
        result.append((bytes(xy), bytes(uv)))
    if tuple(digest(xy + uv) for xy, uv in result) != _SHAPES:
        raise ValueError("changed dice floor poses")
    return tuple(result)


def _original(vertices, arrays):
    if (vertices not in (18, 24, 36, 42, 48) or arrays.keys() != set(range(8))
            or any(arrays[i][:3] != (dim, 0x1406, 0) or len(arrays[i][3]) != vertices * dim * 4
                   for i, dim in enumerate((3, 4, 2, 4, 3, 2, 1, 3)))):
        return None
    marker = arrays[3][3]
    source = struct.unpack_from("<f", marker, 4)[0]
    if not source.is_integer() or not 2 <= source <= 4096:
        return None
    constants = {**_CONSTANTS, 3: (137.125, source, .625, 0.)}
    if any(arrays[i][3] != struct.pack(f"<{len(v)}f", *v) * vertices for i, v in constants.items()):
        return None
    points, depths = zip(*struct.iter_unpack("<8sf", arrays[0][3]), strict=True)
    if not any(all(z == door_poses.DEPTHS[start + j // 6] for j, z in enumerate(depths))
               for start in range(3, 9)):
        return None
    shape = digest(b"".join(points) + arrays[2][3])
    if shape not in _SHAPES:
        return None
    return int(source), _SHAPES.index(shape), arrays


def binding(trace, draws):
    """Recognize an isolated numbered floor batch using the immutable draw stream."""
    if (not 26 <= len(draws) <= 46 or draws[DRAW]["samplers"].get("0", {}).get("rgba_sha256") != _UPLOAD
            or draws[DRAW]["target"] != draws[4]["target"]):
        return None
    original = None

    def normalize(n, count, arrays):
        nonlocal original
        if n != DRAW:
            return count, arrays
        original = _original(count, arrays)
        return 0, {i: (*a[:3], b"") for i, a in arrays.items()}

    if draw_signatures(trace, draws, normalize=normalize)[DRAW] != _STATE:
        return None
    return original


def edits(trace, draws, groups):
    """Expose just one joint replacement on the slab of an exclusive source."""
    original = binding(trace, draws)
    if original is None:
        return {}
    source = original[0]
    owners = [g for g in groups if g["source"] == source or any(n == DRAW for n, _, _ in spans(g))]
    if (len(owners) != 1 or owners[0]["source"] != source or owners[0]["id"] != f"entity-{source}"
            or spans(owners[0]) != ((DRAW, 0, draws[DRAW]["triangles"]),)):
        return {}
    return {(DRAW, 0): {key: {"dice": n} for n, key in enumerate(KEYS, 1)}}


def selection(request):
    """The socket accepts a single one-based track number and no coordinates."""
    if (type(request) is not dict or request.keys() != {"dice"}
            or type(request["dice"]) is not int or not 1 <= request["dice"] <= len(KEYS)):
        raise ValueError("invalid dice floor edit")
    return request["dice"] - 1


def replacement(original, tracks, index):
    """Keep the original depth interval and all non-geometric attributes."""
    _, recorded, arrays = original
    xy, uv = tracks[index]
    count = len(xy) // 8
    z = arrays[0][3]
    first = struct.unpack_from("<f", z, 8)[0]
    last = struct.unpack_from("<f", z, len(z) - 4)[0]
    positions = bytearray()
    for i, (point,) in enumerate(struct.iter_unpack("<8s", xy)):
        depth = (struct.unpack_from("<f", z, 12*i + 8)[0] if len(z) == 12 * count
                 else first + (last-first) * (i//6) / (count//6 - 1))
        positions.extend(struct.pack("<8sf", point, depth))
    data = {0: bytes(positions), 2: uv}
    result = {i: (*a[:3], data[i] if i in data else a[3][:4*a[0]] * count)
              for i, a in arrays.items()}
    if index == recorded and result != arrays:
        raise ValueError("dice floor form did not reproduce its recorded vertices")
    return count, result

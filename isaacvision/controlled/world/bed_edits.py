"""Reconstruct one fixed bed layer in a pinned single-bed IVG1 stack.

``build`` reads the locked v1.7.9b bed animations and PNGs, verifies the
recorded draw and texture against the original, and returns a closed function
that rebuilds the complete trace for one of eleven single-quad controls. The returned
trace changes only the bed draw's geometry/UV/texture-size attributes and its
texture upload record.  Room admission, ownership and replacement labels are
outside this module.
"""

from __future__ import annotations

import struct
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image

from ..capture.graphics import MAX_TRACE, records
from ..io import digest, read
from ..replay.atlas_edits import atlas_quad
from ..replay.validation import matches_json
from ..room import door_poses, doors
from ..visual import assets

KEYS = (
    "bed-isaac", "bed-barren", "bed-mom", "bed-mom-alt",
    "dresser", "vanity", "couch", "couch-alt-0", "couch-alt-1", "tv", "carpet",
)
_ORIGINALS = (KEYS[0], KEYS[2])
_BED_DRAW = 11
_PLAYER_DRAW = 12
_DRAW_COUNT = 26
_VERTICES = 6
_DEPTH = door_poses.DEPTHS[13]
_CORNERS = (0, 1, 2, 2, 1, 3)
_ARRAY_SPECS = ((3, 0x1406, 0), (4, 0x1406, 0), (2, 0x1406, 0), (4, 0x1406, 0),
                (3, 0x1406, 0), (2, 0x1406, 0), (1, 0x1406, 0), (3, 0x1406, 0))
_FORMAT = (6408, 9728, 9728, 33071, 33071)
_MARKER = (137.125, 2.0, 0.625, 0.0)
_PLAYER_UPLOAD = "ac4a71ddc8128bebf915d365e480632f57a8c6a4032d585ea92434de12b15eec"

_ANM2_SHA = {
    "resources/gfx/005.380_bed.anm2":
        "8e9e7c8a9d83748ec7a563bfe6d09f9592a6f48119f6038b0fa11cd3191bc7e5",
    "resources-dlc3/gfx/005.380.10_moms bed.anm2":
        "334e64c5872f07ee0bc2d3a75704409d6d1e3ba34e5af740b4f61b3cd5fec24b",
    "resources-dlc3/gfx/960.001_moms dresser.anm2":
        "79bd41c7976f01a5a2251fcfed59f3a1a8aef5ab16494f39ce1d7e0abfcefc86",
    "resources-dlc3/gfx/960.002_moms vanity.anm2":
        "25edfb989ef30ede2de9e8f60408d3395467833e27a19673430e13c6157a384d",
    "resources-dlc3/gfx/960.003_couch.anm2":
        "bc2b71a80339935fc19e3fa079e7d8ee3f2a88ab4904dc8d7553d0ff6b8eda4e",
    "resources-dlc3/gfx/960.004_tv.anm2":
        "46de9f6874ffaf57bf817cd002036bfdafd91f74e1a12ee2e91e431fac81d60b",
    "resources-dlc3/gfx/1000.074.001_moms carpet.anm2":
        "21ff7477bbe27de1303d8c50aa64f688ff08a3e33824a7b7e2b1a0eec6ac8b9a",
}
_ANM2 = {
    "isaac": {
        "path": "resources/gfx/005.380_bed.anm2",
        "layers": {"0": "gfx/items/pick ups/isaacbed.png"},
        "animations": ("Idle",),
    },
    "mom": {
        "path": "resources-dlc3/gfx/005.380.10_moms bed.anm2",
        "layers": {"0": "gfx/grid/props_momsroom.png"},
        "animations": ("Idle", "Idle2"),
    },
    "dresser": {
        "path": "resources-dlc3/gfx/960.001_moms dresser.anm2",
        "layers": {"0": "gfx/grid/props_momsroom.png"},
        "animations": ("Idle",),
    },
    "vanity": {
        "path": "resources-dlc3/gfx/960.002_moms vanity.anm2",
        "layers": {"0": "gfx/grid/props_momsroom.png"},
        "animations": ("Idle",),
    },
    "couch": {
        "path": "resources-dlc3/gfx/960.003_couch.anm2",
        "layers": {"0": "gfx/grid/props_livingroom.png"},
        "animations": ("Idle", "Idle2"),
    },
    "tv": {
        "path": "resources-dlc3/gfx/960.004_tv.anm2",
        "layers": {"0": "gfx/grid/props_livingroom.png",
                   "1": "gfx/grid/tv_light.png"},
        "animations": ("Idle",),
    },
    "carpet": {
        "path": "resources-dlc3/gfx/1000.074.001_moms carpet.anm2",
        "layers": {"0": "gfx/grid/carpet_momsroom.png"},
        "animations": ("Idle",),
    },
}
# sheet: (file path, PNG sha256, premultiplied RGBA sha256, padded size, upload sha256)
_PNGS = {
    "gfx/items/pick ups/isaacbed.png": (
        "resources/gfx/items/pick ups/isaacbed.png",
        "f224cc6ecf46e537ac47641da61c8c65a9b67010dd626677e1f528b4c4b15c1b",
        "bb76c1dec7e21c8765287ae8ee6145f200906adc87cc8781677de50734935d9c",
        (64, 128),
        "fd3d6e2e40613c24805b62fff0a6957b54a08947cbb18374c26baf9829ae4c52",
    ),
    "gfx/items/pick ups/isaacbed_barren.png": (
        "resources/gfx/items/pick ups/isaacbed_barren.png",
        "24032e4fd9920a53bf2a4b8d0c10f4edcb8697daec28fffc6910f3355b5c6f08",
        "291d836b8edd8f6543609976818ca09276bd90a5f709f21abda15d8e5837332b",
        (64, 128),
        "e6345ef8586819545264a22154330caf7d6aa41e6b0107b170d4e47399c2cc5e",
    ),
    "gfx/grid/props_momsroom.png": (
        "resources-dlc3/gfx/grid/props_momsroom.png",
        "eb03ef8a0b2b62ef177027745fc51379486554ead8c4bc3ebb9a965306957c6f",
        "1f6302e387f8c75da9e758da2e3411e268e6f1c6715bed5200ce890e325f9b61",
        (512, 256),
        "f86b7c0d4ff067cef89028c6ded0bb68a4f9648801882e72577c23696e743137",
    ),
    "gfx/grid/props_livingroom.png": (
        "resources-dlc3/gfx/grid/props_livingroom.png",
        "b73b098ba4ac01de205c16742312e1124aedd76668b37968c4c902a589cbd005",
        "3b1c679385f34d7bf2cd995cb6b90a2193c340af01dec493ce3fbe0fc6bc7df6",
        (512, 512),
        "8231e1b0bc98f21abdb5c255fc39f30f0acddd1287bcdea1ea0c96998b27bee1",
    ),
    "gfx/grid/carpet_momsroom.png": (
        "resources-dlc3/gfx/grid/carpet_momsroom.png",
        "b2651b79cbb5d410902e582c6df09687fc1e7142ea3080a8c8c8fd9c833a6105",
        "edff78bf8e0e1faefa79dea3f1b0fd5c678229491a5bb1555f49e71547ac6d31",
        (256, 256),
        "d11548c71715659cf3683d3a563f88083a6aedc31d0452cdac06c88cb418a787",
    ),
}
# key: (ANM2 id, animation, keyframe, sheet override or None)
_FORMS = {
    "bed-isaac": ("isaac", "Idle", 0, None),
    "bed-barren": ("isaac", "Idle", 0, "gfx/items/pick ups/isaacbed_barren.png"),
    "bed-mom": ("mom", "Idle", 0, None),
    "bed-mom-alt": ("mom", "Idle2", 0, None),
    "dresser": ("dresser", "Idle", 0, None),
    "vanity": ("vanity", "Idle", 0, None),
    "couch": ("couch", "Idle", 0, None),
    "couch-alt-0": ("couch", "Idle2", 0, None),
    "couch-alt-1": ("couch", "Idle2", 1, None),
    "tv": ("tv", "Idle", 0, None),
    "carpet": ("carpet", "Idle", 0, None),
}


def _forms(game: Path) -> dict:
    """Read and verify the pinned ANM2 animations and texture uploads."""
    frames = {}
    for name, spec in _ANM2.items():
        raw = read(game / spec["path"], 1 << 20)
        if digest(raw) != _ANM2_SHA[spec["path"]]:
            raise ValueError("unverified bed animation")
        try:
            root = ElementTree.fromstring(raw)
        except ElementTree.ParseError as exc:
            raise ValueError("invalid bed animation") from exc
        if root.tag != "AnimatedActor":
            raise ValueError("invalid bed animation")
        sheet_nodes = root.findall("./Content/Spritesheets/Spritesheet")
        layer_nodes = root.findall("./Content/Layers/Layer")
        sheets = {}
        for node in sheet_nodes:
            key, path = node.get("Id"), node.get("Path")
            if not key or key in sheets or not path:
                raise ValueError("invalid bed spritesheet")
            sheets[key] = assets.asset_name("gfx/" + path, ".png")
        layer_map = {}
        for node in layer_nodes:
            key, sheet_id = node.get("Id"), node.get("SpritesheetId")
            if not key or key in layer_map or sheet_id not in sheets:
                raise ValueError("invalid bed layer")
            layer_map[key] = sheets[sheet_id]
        if layer_map != spec["layers"] or set(sheets.values()) != set(spec["layers"].values()):
            raise ValueError("unexpected bed sheets or layers")
        animations = {}
        for animation in root.findall("./Animations/Animation"):
            key = animation.get("Name")
            if not key or key in animations:
                raise ValueError("invalid bed animation")
            animations[key] = animation
        for animation_name in spec["animations"]:
            animation = animations.get(animation_name)
            if animation is None:
                raise ValueError("incomplete bed animations")
            frame_count = animation.get("FrameNum")
            if not frame_count or not frame_count.isdigit():
                raise ValueError("invalid bed frame count")
            frame_count = int(frame_count)
            if not 1 <= frame_count <= 4096:
                raise ValueError("invalid bed frame count")
            nonempty = []
            seen = set()
            for track in animation.findall("./LayerAnimations/LayerAnimation"):
                layer_id = track.get("LayerId")
                if layer_id not in spec["layers"] or layer_id in seen:
                    raise ValueError("incomplete bed animation layers")
                seen.add(layer_id)
                keys = track.findall("./Frame")
                if not keys:
                    continue
                delays, selected, start = [], [], 0
                for key in keys:
                    delay_text = key.get("Delay")
                    if not delay_text or not delay_text.isdigit():
                        raise ValueError("invalid bed delay")
                    delay = int(delay_text)
                    if not 1 <= delay <= 4096:
                        raise ValueError("invalid bed delay")
                    if doors.at_frame(track, start) is not key:
                        raise ValueError("hidden bed frame")
                    doors.door_layer(key, (0, 0), 1)
                    delays.append(delay)
                    selected.append(key)
                    start += delay
                if sum(delays) != frame_count:
                    raise ValueError("incomplete bed animation frames")
                nonempty.append((layer_id, selected))
            if len(nonempty) != 1 or nonempty[0][0] != "0":
                raise ValueError("unsupported bed animation layers")
            frames[name, animation_name] = nonempty[0][1]

    uploads = {}
    for sheet_name, (path, file_sha, rgba_sha, size, upload_sha) in _PNGS.items():
        raw = read(game / path, 8 << 20)
        if digest(raw) != file_sha:
            raise ValueError("unverified bed texture")
        try:
            with Image.open(BytesIO(raw), formats=["PNG"]) as image:
                if max(image.size) > 4096:
                    raise ValueError("excessive bed texture dimensions")
                image.load()
                rgba = image.convert("RGBA").convert("RGBa")
                if digest(rgba.tobytes()) != rgba_sha:
                    raise ValueError("unexpected bed texture texels")
                upload = assets.padded_texture(rgba)
                payload = upload.tobytes()
                if upload.size != size or digest(payload) != upload_sha:
                    raise ValueError("unexpected bed upload")
        except OSError as exc:
            raise ValueError("invalid bed texture") from exc
        uploads[sheet_name] = (size, payload)
    if len({(size, digest(payload)) for size, payload in uploads.values()}) != len(uploads):
        raise ValueError("ambiguous texture uploads")

    forms = {}
    for key, (animation, frame_name, frame_index, override) in _FORMS.items():
        keyframes = frames[animation, frame_name]
        if not 0 <= frame_index < len(keyframes):
            raise ValueError("missing bed frame")
        sheet_name = override or _ANM2[animation]["layers"]["0"]
        forms[key] = (keyframes[frame_index], *uploads[sheet_name])
    return forms


def _draw_block(program, vertices, arrays):
    return (struct.pack("<3I", ord("D"), program, vertices)
            + b"".join(struct.pack("<4I", slot, *array[:3]) + array[3]
                       for slot, array in arrays.items())
            + struct.pack("<I", 0xFFFFFFFF))


def _texture_block(fields):
    *head, payload = fields
    return struct.pack("<10I", ord("T"), *head, 1) + payload


def _validate_draws(draws):
    if type(draws) is not list or len(draws) != _DRAW_COUNT:
        raise ValueError("unsupported bed draw stack")
    for index, entry in enumerate(draws):
        if (type(entry) is not dict or entry.get("id") != f"draw-{index}"
                or type(entry.get("program")) is not int
                or type(entry.get("target")) is not int
                or type(entry.get("triangles")) is not int
                or type(entry.get("samplers")) is not dict):
            raise ValueError("invalid bed draw inventory")
    bed = draws[_BED_DRAW]
    if bed["triangles"] != 2 or set(bed["samplers"]) != {"0"}:
        raise ValueError("unsupported bed draw")
    sampler = bed["samplers"]["0"]
    if (type(sampler) is not dict
            or set(sampler) != {"texture", "width", "height", "rgba_sha256"}
            or type(sampler["texture"]) is not int or sampler["texture"] < 0
            or type(sampler["width"]) is not int or sampler["width"] <= 0
            or type(sampler["height"]) is not int or sampler["height"] <= 0
            or type(sampler["rgba_sha256"]) is not str):
        raise ValueError("invalid bed sampler")
    player = draws[_PLAYER_DRAW]
    if player["triangles"] != 4 or set(player["samplers"]) != {"0"}:
        raise ValueError("unsupported player draw")
    psampler = player["samplers"]["0"]
    if (type(psampler) is not dict
            or set(psampler) != {"texture", "width", "height", "rgba_sha256"}
            or psampler.get("width") != 512 or psampler.get("height") != 512
            or psampler.get("rgba_sha256") != _PLAYER_UPLOAD
            or type(psampler.get("texture")) is not int):
        raise ValueError("unsupported player texture")
    return sampler["texture"]


def _scan(trace, target_uid):
    textures, bindings = {}, {}
    target = None
    actual = []
    total = 0
    texture_ordinals, texture_args = [], []
    sampler_refs, state_targets = [], []
    draw_ordinal = draw_args = None
    for current, (kind, args) in enumerate(records(trace)):
        if kind == "texture":
            uid, width, height = args[0], args[1], args[2]
            payload = args[-1]
            if type(width) is not int or type(height) is not int:
                raise ValueError("invalid bed texture record")
            textures[uid] = {"texture": uid, "width": width, "height": height,
                             "rgba_sha256": digest(payload) if payload is not None else None}
            if uid == target_uid:
                texture_ordinals.append(current)
                texture_args.append(args)
        elif kind == "state":
            target = args[0]
            bindings = {}
            if target == target_uid:
                state_targets.append(current)
        elif kind == "clear":
            if target == target_uid:
                raise ValueError("bed texture is a write target")
        elif kind == "uniform" and args[1] == 0x8B5E:
            unit, uid = struct.unpack_from("<II", args[3])
            if uid not in textures:
                raise ValueError("sampler references missing texture")
            bindings[str(unit)] = textures[uid]
            if uid == target_uid:
                sampler_refs.append((current, args[0], unit))
        elif kind == "draw":
            program, vertices, _arrays = args
            total += vertices // 3
            if total > 65536 or target is None or len(actual) >= _DRAW_COUNT:
                raise ValueError("invalid or excessive primitive inventory")
            # A sampler uniform may be inherited by another draw without
            # being set a second time. Count the actual consumers as well.
            if len(actual) != _BED_DRAW and any(s["texture"] == target_uid for s in bindings.values()):
                raise ValueError("bed texture is reused for sampling")
            if len(actual) == _BED_DRAW:
                draw_ordinal, draw_args = current, args
            actual.append({"id": f"draw-{len(actual)}", "program": program,
                           "target": target, "samplers": dict(bindings),
                           "triangles": vertices // 3})
    return (actual, texture_ordinals, texture_args, sampler_refs,
            state_targets, draw_ordinal, draw_args)


def _validated_arrays(vertices, arrays):
    if vertices != _VERTICES or type(arrays) is not dict or set(arrays) != set(range(8)):
        raise ValueError("invalid bed vertex arrays")
    for slot, (dim, kind, norm) in enumerate(_ARRAY_SPECS):
        entry = arrays.get(slot)
        if (type(entry) is not tuple or len(entry) != 4 or entry[0] != dim
                or entry[1] != kind or entry[2] != norm or type(entry[3]) is not bytes
                or len(entry[3]) != _VERTICES * dim * 4):
            raise ValueError("invalid bed vertex array")
    return arrays


def build(game: Path, trace: bytes, draws: list, anchor: tuple[int, int], original: str):
    """Bind one measured bed layer and return its verified replacement closure.

    The returned callable accepts only :data:`KEYS` and returns the complete
    IVG1 bytes with exactly the bed draw and its immutable upload replaced.
    Asking for ``original`` returns the input trace byte-for-byte after an
    actual resource-based reconstruction.  Any missing, ambiguous, reused or
    altered evidence raises ``ValueError``.

    Args:
        game: Local v1.7.9b game directory containing the pinned resources.
        trace: Complete IVG1 bytes for one 26-draw frame with a single bed.
        draws: Exact ``segment.draw_groups(trace)`` inventory from the locked frame.
        anchor: 854x480 screen-pixel integer anchor; divided by two internally.
        original: The bed form already present, only ``bed-isaac`` or ``bed-mom``.

    Returns:
        A callable mapping one key from :data:`KEYS` to complete IVG1 bytes.

    Raises:
        ValueError: If any input, resource, record, array or replacement check fails.
    """
    try:
        return _build(game, trace, draws, anchor, original)
    except ValueError:
        raise
    except (OSError, ElementTree.ParseError, KeyError, TypeError, IndexError,
            AttributeError, struct.error) as exc:
        raise ValueError("invalid bed edit input") from exc


def _build(game, trace, draws, anchor, original):
    if not isinstance(game, Path):
        raise ValueError("invalid game directory")  # noqa: TRY004 - public API contract
    if type(trace) is not bytes or not 76 < len(trace) <= MAX_TRACE:
        raise ValueError("invalid bed trace")
    if (type(anchor) is not tuple or len(anchor) != 2
            or any(type(value) is not int for value in anchor)
            or not (0 <= anchor[0] <= 854 and 0 <= anchor[1] <= 480)):
        raise ValueError("invalid bed anchor")
    if type(original) is not str or original not in _ORIGINALS:
        raise ValueError("unsupported original bed form")
    target_uid = _validate_draws(draws)

    (actual, texture_ordinals, texture_args, sampler_refs,
     state_targets, draw_ordinal, draw_args) = _scan(trace, target_uid)
    if not matches_json(draws, actual) or draw_args is None or len(actual) != _DRAW_COUNT:
        raise ValueError("bed draw inventory does not match IVG1")
    if len(texture_ordinals) != 1 or len(texture_args) != 1:
        raise ValueError("bed texture record is not unique")
    if (len(sampler_refs) != 1 or sampler_refs[0][0] >= draw_ordinal
            or sampler_refs[0][1:] != (draw_args[0], 0)):
        raise ValueError("bed texture is reused for sampling")
    if state_targets:
        raise ValueError("bed texture is reused as a write target")
    if texture_ordinals[0] >= draw_ordinal:
        raise ValueError("bed texture is defined after its draw")

    program, vertices, arrays = draw_args
    _validated_arrays(vertices, arrays)
    texture = texture_args[0]
    if (texture[0] != target_uid or tuple(texture[3:8]) != _FORMAT
            or type(texture[8]) is not bytes
            or len(texture[8]) != 4 * texture[1] * texture[2]):
        raise ValueError("invalid bed texture record")
    old_tex = _texture_block(texture)
    old_draw = _draw_block(program, vertices, arrays)
    if trace.count(old_tex) != 1 or trace.count(old_draw) != 1:
        raise ValueError("bed record is not unique")

    forms = _forms(game)
    frame, upload_size, upload_payload = forms[original]
    anchor_xy = (anchor[0] / 2, anchor[1] / 2)
    crop, corners = doors.door_layer(frame, anchor_xy, 1)
    points = b"".join(struct.pack("<3f", *corners[v], _DEPTH) for v in _CORNERS)
    expected = {
        0: (3, 0x1406, 0, points),
        1: (4, 0x1406, 0, struct.pack("<4f", 1.0, 1.0, 1.0, 1.0) * _VERTICES),
        2: (2, 0x1406, 0, atlas_quad(upload_size, crop)),
        3: (4, 0x1406, 0, struct.pack("<4f", *_MARKER) * _VERTICES),
        4: (3, 0x1406, 0, struct.pack("<3f", 0.0, 0.0, 0.0) * _VERTICES),
        5: (2, 0x1406, 0, struct.pack("<2f", *upload_size) * _VERTICES),
        6: (1, 0x1406, 0, struct.pack("<f", 0.0) * _VERTICES),
        7: (3, 0x1406, 0, struct.pack("<3f", 0.0, 0.0, 0.0) * _VERTICES),
    }
    if arrays != expected:
        raise ValueError("bed arrays do not match the recorded layer")
    if (tuple(texture[1:3]) != upload_size
            or texture[8] != upload_payload):
        raise ValueError("bed texture does not match the original form")

    pose_data = {}
    for key in KEYS:
        form_frame, size, payload = forms[key]
        form_crop, form_corners = doors.door_layer(form_frame, anchor_xy, 1)
        form_points = b"".join(
            struct.pack("<3f", *form_corners[v], _DEPTH) for v in _CORNERS)
        form_uv = atlas_quad(size, form_crop)
        form_size = struct.pack("<2f", *size) * _VERTICES
        pose_data[key] = (size, form_points, form_uv, form_size, payload)

    def replace(key):
        if type(key) is not str or key not in KEYS:
            raise ValueError("invalid bed candidate")
        size, new_points, new_uv, new_size, payload = pose_data[key]
        new_data = {0: new_points, 2: new_uv, 5: new_size}
        new_arrays = {slot: (*array[:3], new_data.get(slot, array[3]))
                      for slot, array in arrays.items()}
        new_tex_args = (target_uid, size[0], size[1], *texture[3:8], payload)
        new_draw = _draw_block(program, vertices, new_arrays)
        new_tex = _texture_block(new_tex_args)
        if len(trace) + len(new_tex) - len(old_tex) > MAX_TRACE:
            raise ValueError("replaced bed trace exceeds size limit")
        if key == original and (new_draw != old_draw or new_tex != old_tex):
            raise ValueError("original bed form did not reproduce the trace")
        output = trace.replace(old_tex, new_tex, 1).replace(old_draw, new_draw, 1)
        if len(output) > MAX_TRACE or output[:76] != trace[:76]:
            raise ValueError("invalid bed replacement header")
        if output.count(new_tex) != 1 or output.count(new_draw) != 1:
            raise ValueError("replacement bed record is not unique")
        expected_changes = sorted(
            ordinal for ordinal, changed in (
                (texture_ordinals[0], new_tex != old_tex),
                (draw_ordinal, new_draw != old_draw)) if changed)
        if key == original and (output != trace or expected_changes):
            raise ValueError("original bed form differs from the input trace")
        if key != original and (output == trace or not expected_changes):
            raise ValueError("replacement bed form did not change the trace")
        _verify_reparse(trace, output, expected_changes, texture_ordinals[0],
                        draw_ordinal, new_tex_args, (program, vertices, new_arrays))
        return output

    return replace


def _verify_reparse(original, output, changes, tex_ordinal, draw_ordinal,
                    new_tex_args, new_draw_args):
    old_records = records(original)
    new_records = records(output)
    index = 0
    changed = []
    while True:
        before = next(old_records, None)
        after = next(new_records, None)
        if before is None and after is None:
            break
        if before is None or after is None:
            raise ValueError("bed edit changed the record count")
        if before != after:
            if before[0] != after[0]:
                raise ValueError("bed edit changed a command type")
            changed.append(index)
            if index == tex_ordinal:
                if after[0] != "texture" or after[1] != new_tex_args:
                    raise ValueError("bed texture replacement differs")
            elif index == draw_ordinal:
                if after[0] != "draw" or after[1] != new_draw_args:
                    raise ValueError("bed draw replacement differs")
            else:
                raise ValueError("bed edit changed an unexpected record")
        index += 1
    if changed != changes:
        raise ValueError("bed edit changed unexpected records")

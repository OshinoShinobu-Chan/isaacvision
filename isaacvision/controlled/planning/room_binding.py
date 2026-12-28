"""Bind STB1 configurations to the actual RoomConfig, independently of rendered labels."""

import struct
from pathlib import Path

from ..io import canonical, digest, read

# The base stage has every type-1 variant in [0,1161]. FUN_00872930 merges
# Mod content in order, retaining OriginalVariant (007e5840) and allocating
# the next free number on each collision. Never use this pack for other runs.
_BASEMENT = "01.basement.stb"
_BASE_HASH = "524406fcb10c6275995292c0bd024cfc43d3d30c32b233e55d4d514573d963b0"
_MAPPED = {
    "26.the void.stb": (1162, 134, "5c077e0f349a0627addd1f6b236f9669051938a75b4a193730caf9c5a1280e87"),
    "34.mortis.stb": (1296, 1, "dddacc9bf8f05f64e1c0002765badc88d8347c06a8ba03b285467617033d7abf"),
}
CONTENT = Path("content-dlc3/rooms") / _BASEMENT
VERSION = "iv-room-config/1"

# The original record observed on a normal new run at seed 1234567. Its
# configuration can also be loaded with goto; the cell and clocks distinguish
# the two paths. Neither the template nor a successful readback labels a room.
START_TEMPLATE = {
    "file": "00.special rooms.stb", "index": 2,
    "record_sha256": "9ce3f93e59ab8c5e4e3b79ed11c3f4f9a05bca9a15099bb39084b9c735bcc99a",
    "layout_sha256": "bbdee16a72775ef4ba0bfcfe45b03b1e888fa9391a729776c82519f7a4f29cd4",
    "config_sha256": "3e716dfbd850de5832474e2195de6f0c8d2fbbeef1c5ec8877120435e3a1b699",
}
START_EXPECTED = {"type": 1, "variant": 2, "subtype": 0, "shape": 1, "config_stage_id": 0}


def mapped_content(source: Path) -> bytes:
    """Retain the byte-exact original entries, combining only the STB1 headers."""
    root = source / "resources-dlc3/rooms"
    if digest(read(root / _BASEMENT)) != _BASE_HASH:
        raise ValueError("mapped rooms require the pinned Basement variant range")
    records = []
    total = 0
    for name, (_, count, pin) in _MAPPED.items():
        data = read(root / name)
        if data[:8] != struct.pack("<4sI", b"STB1", count) or digest(data) != pin:
            raise ValueError(f"unexpected mapped room source: {name}")
        records.append(data[8:])
        total += count
    return struct.pack("<4sI", b"STB1", total) + b"".join(records)


def mapped_variant(name: str, index: int) -> int:
    """Translate a source record number to its effective private Mod variant."""
    if name not in _MAPPED or type(index) is not int or not 0 <= index < _MAPPED[name][1]:
        raise ValueError("unknown mapped room")
    return _MAPPED[name][0] + index


def _door_slot(shape, x, y):
    # FUN_007e43c0, including the inside corner of each L. These are
    # configuration bits, not a claim that those doors were drawn.
    if x in (-1, 12) and y in (3, 10):
        return 0 if y == 3 else 4
    if x in (13, 26) and y in (3, 10):
        return 2 if y == 3 else 6
    if x in (6, 19):
        upper = 1 if x == 6 else 5
        if y == -1 or (y == 6 and shape == (9 if x == 6 else 10)):
            return upper
        if y == 14 and shape == (11 if x == 6 else 12):
            return upper
        if y in (7, 14):
            return upper + 2
    raise ValueError(f"unsupported enabled door: shape={shape}, ({x}, {y})")


def _float_bits(number):
    return struct.unpack("<I", struct.pack("<f", number))[0]


def config_digest(row: dict) -> str:
    """Hash the ordered RoomConfig fields exposed by 008033f0, before spawning."""
    doors = 0
    for x, y in row["enabled_doors"]:
        doors |= 1 << _door_slot(row["shape"], x, y)
    spawns = [[p["x"], p["y"], [
        [e["type"], e["variant"], e["subtype"], _float_bits(e["weight"])]
        for e in p["candidates"]]] for p in row["spawn_points"]]
    return digest(canonical([row["type"], row["variant"], row["subtype"], row["shape"],
                             row["width"], row["height"], row["difficulty"], _float_bits(row["weight"]),
                             doors, spawns]))


def _stage_parts(command):
    # 00666879–00666a1c passes these suffix values to FUN_00713960.
    number = command.rstrip("abcd")
    return int(number), {"": 0, "a": 1, "b": 2, "c": 4, "d": 5}[command[len(number):]]


def _config_stage(command):
    # FUN_00706110 -> FUN_007e79c0:43–66, normal non-Greed branch.
    # The first eight stages share configurations in pairs (e.g. 1a/2a).
    stage, kind = _stage_parts(command)
    if stage <= 8:
        pair = (stage - 1) // 2
        return 27 + pair * 2 + (kind - 4) if kind >= 4 else 1 + pair * 3 + kind
    if stage == 9:
        return 36 if kind == 4 else 13
    if stage in (12, 13):
        return 26 if stage == 12 else 35
    return 2 * (stage - 3) + kind


def _requested_config_stage(scene: dict) -> int | None:
    # FUN_006655c0:2911–2925,2953–2962: s.* always reads configuration
    # zero. For d.* and x.* a stage command selects the source even if
    # the recipe also supplied an explicit configuration ID.
    if scene.get("room") is None:
        return None
    if scene["room"].startswith("s."):
        return 0
    return _config_stage(scene["stage"]) if scene.get("stage") is not None else None


def check_stage(scene: dict, obs: dict) -> None:
    """Validate the actual level and the separate source of a goto configuration."""
    if scene.get("stage") is not None:
        stage, kind = _stage_parts(scene["stage"])
        if (type(obs.get("stage")) is not int or obs["stage"] != stage
                or type(obs.get("stage_type")) is not int or obs["stage_type"] != kind):
            raise ValueError("unexpected runtime stage or stage type")
    source = _requested_config_stage(scene)
    if source is not None and (type(obs.get("config_stage_id")) is not int or obs["config_stage_id"] != source):
        raise ValueError("unexpected room configuration stage")


def diagnostic_configs(inventory: dict, episodes: list) -> dict[str, tuple[int, str]]:
    """Resolve template-free goto requests without assigning a training layout.

    The stage of play can differ from the catalog's default for special
    rooms. The configuration stage, when supplied, identifies the source.
    Never choose between two source rows using the observed game response.
    """
    requested = [ep for ep in episodes if ep["template"] is None and ep["scene"]["room"] is not None]
    if not requested:
        return {}
    names = {ep["scene"]["room"] for ep in requested}
    by_name = {name: [] for name in names}
    for row in inventory["rooms"]:
        dest = row.get("destination")
        if dest is not None and dest["room"] in names:
            by_name[dest["room"]].append(row)
    result = {}
    for ep in requested:
        scene = ep["scene"]
        expected = scene["expected"] or {}
        name = scene["room"]
        stage_id = expected.get("config_stage_id")
        source = _requested_config_stage(scene)
        matches = []
        for row in by_name[name]:
            dest = row["destination"]
            if (stage_id is not None and dest["config_stage_id"] != stage_id
                    or source is not None and dest["config_stage_id"] != source):
                continue
            matches.append(row)
        if len(matches) != 1:
            raise ValueError("missing or ambiguous diagnostic room configuration")
        row, = matches
        sid = row["destination"]["config_stage_id"]
        if (type(sid) is not int or int(name.rsplit(".", 1)[1]) != row["variant"]
                or any(row[k] != v for k, v in expected.items() if k != "config_stage_id")
                or config_digest(row) != row.get("config_sha256")):
            raise ValueError("diagnostic room differs from the locked catalog")
        result[ep["episode_id"]] = (sid, row["config_sha256"])
    return result


def check_bound_room(episode: dict, obs: dict, diagnostic: tuple[int, str] | None) -> None:
    """Require a separate locked catalog pin for each template-free goto segment."""
    scene = episode["scene"]
    if scene["room"] is not None and episode["template"] is None:
        if diagnostic is None or episode["split"] != "targeted":
            raise ValueError("missing diagnostic room configuration pin")
        sid, pin = diagnostic
        if (type(sid) is not int or type(obs.get("config_stage_id")) is not int or obs["config_stage_id"] != sid
                or type(obs.get("variant")) is not int
                or obs["variant"] != int(scene["room"].rsplit(".", 1)[1])):
            raise ValueError("unexpected diagnostic room destination")
        # Only the in-memory comparison uses this digest. The saved episode
        # retains template=None and stays excluded from training and quotas.
        episode = {**episode, "template": {"config_sha256": pin}}
    elif diagnostic is not None:
        raise ValueError("unexpected diagnostic room configuration pin")
    check_template(episode, obs)


def check_template(episode: dict, obs: dict):
    """Check both the requested destination and the original configuration readback."""
    scene = episode["scene"]
    check_stage(scene, obs)
    expected = scene["expected"] or {}
    template = episode.get("template")
    if any(command.startswith("closedoor ") for command in scene.get("commands", ())):
        # This diagnostic manipulates a door in the original cell. Keep
        # the request template-free, but require the same start readback.
        if (episode.get("split") != "targeted" or template is not None
                or scene["expected"] is not None or scene["room"] is not None
                or scene["seed"] != 1234567 or not 0 <= scene["tick"] <= 12):
            raise ValueError("invalid start-room door diagnostic")
        expected = START_EXPECTED
    if any(type(obs.get(k)) is not int or obs[k] != v for k, v in expected.items()):
        raise ValueError("unexpected runtime room configuration")
    # FUN_00711e60:404-448 sets the starting cell to 0x54. Check the
    # untouched run also on template-less diagnostic copies of this request.
    if scene.get("room") is None and (template is not None or expected):
        frame = 75 + scene["tick"]
        origin = {"seed": scene["seed"], "tick": scene["tick"], "frame": frame,
                  "room_frame": frame, "stage": 1, "stage_type": 0, "room_index": 0x54,
                  "difficulty": 0, "enter_door": -1, "curses": 0}
        if (scene.get("stage") is not None or canonical(expected) != canonical(START_EXPECTED)
                or any(type(obs.get(k)) is not int or obs[k] != v for k, v in origin.items())
                or digest(canonical(obs.get("room_config"))) != START_TEMPLATE["config_sha256"]):
            raise ValueError("unexpected new-run start configuration or transition")
        if template is None:
            template = START_TEMPLATE
    elif template is None:
        return
    config = obs.get("room_config")
    if (type(config) is not list or len(config) != 10
            or any(type(obs.get(k)) is not int for k in
                   ("config_type", "original_variant", "subtype", "config_shape", "type", "shape"))
            or config[:4] != [obs["config_type"], obs["original_variant"], obs["subtype"], obs["config_shape"]]
            or config[0] != obs["type"] or config[3] != obs["shape"]
            or digest(canonical(config)) != template.get("config_sha256")):
        raise ValueError("loaded room does not match the locked STB1 configuration")

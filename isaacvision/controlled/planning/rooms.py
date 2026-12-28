"""Static inventory and representative selection for non-Greed STB1 rooms."""

import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from stat import S_ISREG
from struct import Struct

from isaacvision.dataset.domains import DEDICATED_ROOM_TYPES

__all__ = ["TARGETED_TYPES", "VIEWPORTS", "catalog"]

# Little-endian fields read by FUN_007e5400 and FUN_007e5840 (v1.7.9b).
_HEADER = Struct("<4sI")
_ROOM = Struct("<IIIBh")
_WEIGHT = Struct("<f")
_LAYOUT = Struct("<BBBBH")
_DOOR = Struct("<hhB")
_POINT = Struct("<hhB")
_CANDIDATE = Struct("<HHHf")
_MIN_ROOM_BYTES = _ROOM.size + _WEIGHT.size + _LAYOUT.size
VIEWPORTS = (0, 1, 1, 1, 2, 2, 2, 2, 4, 3, 3, 3, 3)
TARGETED_TYPES = DEDICATED_ROOM_TYPES

_MAX_DIRECTORY_ENTRIES = 1024
_MAX_FILES = 128
_MAX_FILE_BYTES = 16 * 1024 * 1024
_MAX_CATALOG_BYTES = 32 * 1024 * 1024
_MAX_ROOMS = 100_000

_Triple = tuple[int, int, int]
_Coordinates = tuple[tuple[int, int], ...]
_Group = tuple[str, int, int, _Coordinates]


@dataclass(slots=True)
class _RoomEntry:
    row: dict
    enabled_doors: _Coordinates
    triples: set[_Triple]

    def group(self) -> _Group:
        return self.row["file"], self.row["subtype"], self.row["shape"], self.enabled_doors

    def order(self) -> tuple:
        return (
            self.row["file"], self.row["type"], self.row["subtype"], self.row["shape"],
            self.enabled_doors, self.row["variant"],
        )


@dataclass(slots=True)
class _Reader:
    file: str
    data: bytes
    offset: int = 0
    index: int | None = None

    def fail(self, message: str) -> None:
        record = "" if self.index is None else f" room {self.index}"
        raise ValueError(f"{self.file}{record}, byte {self.offset}: {message}")

    def require(self, size: int, field: str) -> None:
        if self.offset + size > len(self.data):
            self.fail(f"truncated {field}")

    def unpack(self, layout: Struct, field: str) -> tuple:
        self.require(layout.size, field)
        fields = layout.unpack_from(self.data, self.offset)
        self.offset += layout.size
        return fields

    def read(self, size: int, field: str) -> bytes:
        self.require(size, field)
        start = self.offset
        self.offset += size
        return self.data[start:self.offset]


def _read_file(path: Path, byte_budget: int) -> bytes:
    if not S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{path}: STB1 source must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    with open(path, "rb", opener=lambda name, _: os.open(name, flags)) as stream:
        before = os.fstat(stream.fileno())
        if not S_ISREG(before.st_mode):
            raise ValueError(f"{path}: STB1 source must be a regular file")
        if before.st_size > byte_budget:
            raise ValueError(f"{path}: STB1 byte limit exceeded")
        data = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
        if len(data) != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
            raise ValueError(f"{path}: STB1 source changed while reading")
    return data


def _valid_weight(reader: _Reader, weight: float) -> None:
    if not isfinite(weight) or weight < 0:
        reader.fail("weight must be finite and non-negative")


def _parse_room(reader: _Reader) -> _RoomEntry:
    start = reader.offset
    room_type, variant, subtype, difficulty, name_size = reader.unpack(_ROOM, "room header")
    if name_size < 0:
        reader.fail("negative room name length")
    name = reader.read(name_size, "room name")
    (weight,) = reader.unpack(_WEIGHT, "room weight")
    _valid_weight(reader, weight)

    layout_start = reader.offset
    width, height, shape, door_count, point_count = reader.unpack(_LAYOUT, "layout header")
    if not width or not height or not 1 <= shape < len(VIEWPORTS):
        reader.fail("unsupported room dimensions or shape")
    reader.require(door_count * _DOOR.size + point_count * _POINT.size, "layout entries")

    doors = []
    enabled_doors = set()
    for _ in range(door_count):
        x, y, flag = reader.unpack(_DOOR, "door")
        doors.append({"x": x, "y": y, "enabled": bool(flag)})
        if flag:
            enabled_doors.add((x, y))

    spawn_points = []
    triples = set()
    multi_candidate = False
    for _ in range(point_count):
        x, y, count = reader.unpack(_POINT, "spawn point")
        reader.require(count * _CANDIDATE.size, "spawn candidates")
        candidates = []
        for _ in range(count):
            entity_type, entity_variant, entity_subtype, chance = reader.unpack(
                _CANDIDATE, "spawn candidate"
            )
            _valid_weight(reader, chance)
            triples.add((entity_type, entity_variant, entity_subtype))
            candidates.append({
                "type": entity_type, "variant": entity_variant, "subtype": entity_subtype,
                "weight": chance,
            })
        multi_candidate |= count > 1
        spawn_points.append({"x": x, "y": y, "candidates": candidates})

    enabled_doors = tuple(sorted(enabled_doors))
    row = {
        "file": reader.file,
        "index": reader.index,
        "type": room_type,
        "variant": variant,
        "subtype": subtype,
        "difficulty": difficulty,
        "weight": weight,
        "width": width,
        "height": height,
        "shape": shape,
        "doors": doors,
        "enabled_doors": [list(coords) for coords in enabled_doors],
        "spawn_points": spawn_points,
        "multi_candidate": multi_candidate,
        "record_sha256": sha256(reader.data[start:reader.offset]).hexdigest(),
        "layout_sha256": sha256(reader.data[layout_start:reader.offset]).hexdigest(),
        "positions": VIEWPORTS[shape] + multi_candidate,
        "selected": False,
        "reason": "not_selected",
    }
    try:
        row["name"] = name.decode("utf-8")
    except UnicodeDecodeError:
        # The loader reads name bytes without validating an encoding.
        row["name"] = None
        row["name_hex"] = name.hex()
    return _RoomEntry(row, enabled_doors, triples)


def _parse_file(file: str, data: bytes, room_budget: int) -> list[_RoomEntry]:
    reader = _Reader(file, data)
    magic, count = reader.unpack(_HEADER, "STB1 header")
    if magic != b"STB1":
        reader.fail("expected STB1 magic")
    if count > room_budget:
        reader.fail("STB1 room count limit exceeded")
    reader.require(count * _MIN_ROOM_BYTES, "declared STB1 records")
    entries = []
    room_ids = set()
    for index in range(count):
        reader.index = index
        entry = _parse_room(reader)
        room_id = (entry.row["type"], entry.row["variant"])
        if room_id in room_ids:
            reader.fail(f"duplicate (type, variant) {room_id}")
        room_ids.add(room_id)
        entries.append(entry)
    reader.index = None
    if reader.offset != len(data):
        reader.fail("trailing bytes after declared STB1 records")
    return entries


def _partition(entries: list[_RoomEntry]) -> Counter:
    layout_counts = Counter()
    splits = {}
    for entry in entries:
        row = entry.row
        digest = row["layout_sha256"]
        if row["type"] in TARGETED_TYPES:
            split = "targeted"
            row["reason"] = "targeted_only"
        else:
            # Compare the first 64 digest bits to fixed 80/10/10 thresholds.
            value = int(digest[:16], 16) * 10
            if value < 8 * 2**64:
                split = "train"
            elif value < 9 * 2**64:
                split = "val"
            else:
                split = "test"
        if splits.setdefault(digest, split) != split:
            raise ValueError(f"layout {digest} occurs in both targeted and regular rooms")
        row["split"] = split
        layout_counts[digest] += 1
    return layout_counts


@dataclass(frozen=True, slots=True)
class _LayoutFeatures:
    coords: frozenset[tuple[int, int]]
    density: int
    near_doors: int
    multi_candidate: int


def _layout_features(entry: _RoomEntry) -> _LayoutFeatures:
    row = entry.row
    points = [point for point in row["spawn_points"] if point["candidates"]]
    coords = frozenset((point["x"], point["y"]) for point in points)
    # Grid proximity is a sampling feature; actual occlusion is measured in-game.
    near_doors = sum(
        any(abs(x - door_x) + abs(y - door_y) <= 2 for door_x, door_y in entry.enabled_doors)
        for x, y in coords
    )
    multi_candidate = sum(len(point["candidates"]) > 1 for point in points)
    return _LayoutFeatures(
        coords,
        1000 * len(coords) // (row["width"] * row["height"]),
        1000 * near_doors // max(1, len(coords)),
        1000 * multi_candidate // max(1, len(points)),
    )


def _layout_distance(first: _LayoutFeatures, second: _LayoutFeatures) -> int:
    common = len(first.coords & second.coords)
    union = len(first.coords) + len(second.coords) - common
    return (
        1000 * (union - common) // max(1, union)
        + abs(first.density - second.density)
        + abs(first.near_doors - second.near_doors)
        + abs(first.multi_candidate - second.multi_candidate)
    )


def _diverse_fill(group: list[_RoomEntry], slots: int, seed: int) -> list[_RoomEntry]:
    features = {entry.row["variant"]: _layout_features(entry) for entry in group}
    selected = [entry for entry in group if entry.row["selected"]]
    candidates = {entry.row["variant"]: entry for entry in group if not entry.row["selected"]}
    layouts = {entry.row["layout_sha256"] for entry in selected}
    # Fix integer encoding and SHA-256 ordering so ties survive interpreter restarts.
    seed_bytes = seed.to_bytes((seed.bit_length() + 8) // 8, "big", signed=True)
    ties = {
        variant: sha256(seed_bytes + bytes.fromhex(entry.row["record_sha256"])).digest()
        for variant, entry in candidates.items()
    }
    nearest = {
        variant: min(
            (_layout_distance(features[variant], features[entry.row["variant"]])
             for entry in selected),
            default=0,
        )
        for variant in candidates
    }

    def rank(variant: int) -> tuple:
        return (
            -nearest[variant], candidates[variant].row["layout_sha256"] in layouts,
            ties[variant], variant,
        )

    fill = []
    for _ in range(slots):
        variant = min(candidates, key=rank)
        entry = candidates.pop(variant)
        layouts.add(entry.row["layout_sha256"])
        fill.append(entry)
        for other in candidates:
            distance = _layout_distance(features[other], features[variant])
            nearest[other] = min(nearest[other], distance) if selected else distance
        selected.append(entry)
    return fill


def _select(entries: list[_RoomEntry], cap: int, diverse: bool, seed: int) -> dict:
    regular = [entry for entry in entries if entry.row["split"] != "targeted"]
    groups = defaultdict(list)
    by_triple = defaultdict(list)
    for entry in regular:
        if entry.row["type"] == 1:
            groups[entry.group()].append(entry)
        for triple in entry.triples:
            by_triple[triple].append(entry)

    remaining = {key: min(cap, len(group)) for key, group in groups.items()}
    covered = Counter()

    def select(entry: _RoomEntry, reason: str, triple: _Triple | None = None) -> None:
        entry.row["selected"] = True
        entry.row["reason"] = reason
        if triple is not None:
            entry.row["selection_triple"] = list(triple)
        covered.update(entry.triples)

    for entry in regular:
        if entry.row["type"] != 1:
            select(entry, "non_normal")
        elif len(groups[entry.group()]) <= cap:
            select(entry, "group_within_cap")
            remaining[entry.group()] -= 1

    def rank(entry: _RoomEntry) -> tuple:
        return (-sum(triple not in covered for triple in entry.triples), entry.order())

    triples = sorted(by_triple, key=lambda triple: (len(by_triple[triple]), triple))
    for triple in triples:
        if triple in covered:
            continue
        # Any entry containing an uncovered triple is unselected; all non-normal
        # entries are already selected, so these candidates are normal rooms.
        candidates = (entry for entry in by_triple[triple] if remaining[entry.group()] > 0)
        best = min(candidates, key=rank, default=None)
        if best is not None:
            select(best, "triple_priority", triple)
            remaining[best.group()] -= 1

    for key, group in groups.items():
        slots = remaining[key]
        if not slots:
            continue
        if diverse:
            for entry in _diverse_fill(group, slots, seed):
                select(entry, "diverse_fill")
        else:
            candidates = (entry for entry in group if not entry.row["selected"])
            for entry in sorted(candidates, key=lambda entry: entry.row["variant"])[:slots]:
                select(entry, "variant_fill")

    initial = covered.copy()
    initial_rooms = [entry for entry in regular if entry.row["selected"]]
    for triple in triples:
        if triple not in covered:
            select(min(by_triple[triple], key=rank), "triple_supplement", triple)

    selected = [entry for entry in regular if entry.row["selected"]]
    return {
        "regular": len(regular),
        "groups": len(groups),
        "initial_selected": len(initial_rooms),
        "initial_positions": sum(entry.row["positions"] for entry in initial_rooms),
        "initial_triples": len(initial),
        "supplemental_selected": len(selected) - len(initial_rooms),
        "selected": len(selected),
        "positions": sum(entry.row["positions"] for entry in selected),
        "triples": len(covered),
        "triple_coverage": [
            {
                "triple": list(triple),
                "templates": len(by_triple[triple]),
                "initial_selected_templates": initial[triple],
                "selected_templates": covered[triple],
            }
            for triple in triples
        ],
    }


def catalog(game_dir: Path, *, cap: int = 4, diverse: bool = False, seed: int = 1) -> dict:
    """Inventory direct ``resources-dlc3/rooms/*.stb`` files without launching the game.

    Rooms are returned in filename and zero-based record order. Each row retains
    raw door/spawn ordering and separate record and layout SHA-256 digests. Layout
    bytes run from width through the last spawn candidate (including its weight).
    The layout digest alone assigns regular rooms to a fixed train/val/test split;
    types 25/26 are targeted-only. Conflicting targeted and regular layouts fail.

    ``cap`` is the positive per-group initial quota. ``diverse`` enables
    farthest-first filling using layout features, with ``seed`` as its tie-break
    input. Selection, coverage and positions are static plans; loading, natural
    availability, visible entities and effective stage configuration are unverified.

    Raises:
        OSError: A source directory or file cannot be read.
        ValueError: An option, source file or layout is invalid or exceeds a bound.
    """
    if type(cap) is not int or cap < 1:
        raise ValueError("room cap must be a positive integer")
    if type(diverse) is not bool or type(seed) is not int:
        raise ValueError("diverse must be boolean and seed must be an integer")

    paths = []
    rooms_dir = Path(game_dir) / "resources-dlc3" / "rooms"
    with os.scandir(rooms_dir) as directory:
        for index, entry in enumerate(directory):
            if index >= _MAX_DIRECTORY_ENTRIES:
                raise ValueError(f"{rooms_dir}: directory entry limit exceeded")
            if entry.name.endswith(".stb"):
                paths.append(Path(entry.path))
                if len(paths) > _MAX_FILES:
                    raise ValueError(f"{rooms_dir}: STB1 file count limit exceeded")
    if not paths:
        raise ValueError(f"{rooms_dir}: no direct .stb room files")

    entries = []
    files = []
    fingerprint = sha256()
    byte_budget = _MAX_CATALOG_BYTES
    for path in sorted(paths, key=lambda path: path.name):
        data = _read_file(path, min(_MAX_FILE_BYTES, byte_budget))
        parsed = _parse_file(path.name, data, _MAX_ROOMS - len(entries))
        digest = sha256(data).digest()
        fingerprint.update(path.name.encode("utf-8") + b"\0" + digest)
        files.append({
            "file": path.name, "sha256": digest.hex(), "records": len(parsed), "bytes": len(data),
        })
        byte_budget -= len(data)
        entries.extend(parsed)

    layouts = _partition(entries)
    stats = _select(entries, cap, diverse, seed)
    rows = [entry.row for entry in entries]
    targeted = [row for row in rows if row["split"] == "targeted"]
    stats.update(
        total=len(rows),
        files=len(files),
        normal=sum(row["type"] == 1 for row in rows),
        targeted=len(targeted),
        targeted_positions=sum(row["positions"] for row in targeted),
        multi_candidate=sum(row["multi_candidate"] for row in rows),
        layout_groups=len(layouts),
        shared_layout_groups=sum(count > 1 for count in layouts.values()),
        splits=dict.fromkeys(("train", "val", "test", "targeted"), 0),
    )
    for row in rows:
        stats["splits"][row["split"]] += 1
    return {
        "fingerprint": fingerprint.hexdigest(),
        "files": files,
        "stats": stats,
        "rooms": rows,
    }

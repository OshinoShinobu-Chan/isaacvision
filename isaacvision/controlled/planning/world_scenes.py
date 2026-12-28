"""Distribute world-load requests without treating spawn counts as labels.

Each of four independently rebuildable plans requests one quarter of every
split/bin cell. The five local request streams have already been packed.
Preserve each packed prefix once across the four plans; additional actors can
invalidate its visual conditions, including a previously clear presentation.
Only the certified 21-lane detector result determines the observed load.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from isaacvision.dataset import coverage

from ..io import canonical
from .rooms import VIEWPORTS

PROFILES = ("world-1", "world-2", "world-3", "world-4")
VERSION = "iv-world/3"
LARGE_ROOM = "大房间原版生成点"
_CURSES = (0, 1, 4, 8, 32, 64)
# Reserve only native-spawn slots. Bin 0 contains no such slots.
_LARGE_TARGETS = {
    "train": (0, 72, 152, 208, 144, 56, 8),
    "validation": (0, 9, 19, 26, 18, 7, 1),
    "test": (0, 9, 19, 26, 18, 7, 1),
}
# Centers near the measured load probes, with variation inside a target bin.
# These are scheduling weights for commands, never an estimate of visibility.
_CENTERS = (1, 8, 15, 24, 39, 63, 89)
_RADII = (0, 1, 2, 4, 7, 12, 7)
_STRIDES = (5, 7, 11, 13, 17, 19, 23, 25)  # Each coprime to the 18 x 6 grid.
_TICKS = (1, 2, 3, 4, 5, 6)


def targets(profile):
    """Return the integer requests for one shard in the fixed split order."""
    size = len(PROFILES)
    quotas = coverage.WORLD_BIN_QUOTAS
    if (profile not in PROFILES or len(quotas) != len(_CENTERS)
            or any(len(row) != len(coverage.SPLITS) or any(
                type(q) is not int or q <= 0 or q % size for q in row) for row in quotas)):
        raise ValueError("invalid world request profile or indivisible quota")
    return {split: [row[i] // size for row in quotas] for i, split in enumerate(coverage.SPLITS)}


def _anchors(packed, master, shard):
    by_split = {split: [] for split in coverage.SPLITS}
    for number, row in enumerate(packed):
        if (type(row["number"]) is not int or row["number"] != number
                or row["split"] not in by_split or type(row["template"]) is not dict):
            raise ValueError("invalid packed world source")
        by_split[row["split"]].append(row)
    for split, rows in by_split.items():
        # Shuffle before sharding so round order cannot concentrate one
        # identity or one HUD position in a single bin.
        rows.sort(key=lambda row: sha256(canonical([master, "world", row["episode_id"]])).digest())
        by_split[split] = rows[shard::len(PROFILES)]
    return by_split


def _pools(rooms, split, master):
    source = "val" if split == "validation" else split
    candidates = [row for row in rooms if row["split"] == source and "destination" in row
                  and row["type"] == row["shape"] == 1 and len(row["spawn_points"]) <= 12]
    candidates.sort(key=lambda row: (
        sha256(canonical([master, "world", row["record_sha256"]])).digest(), row["file"], row["index"]))
    empty = [row for row in candidates if not row["spawn_points"]]
    sparse = [row for row in candidates if 1 <= len(row["spawn_points"]) <= 2]
    occupied = [row for row in candidates if row["spawn_points"]]
    if not empty or not occupied:
        raise ValueError(f"insufficient world backgrounds for {split}")
    return empty, sparse or empty, occupied


def _large_rooms(rooms, split, master, shard):
    """Select different layouts across shards, preferring gaps in the baseline."""
    size = len(PROFILES)
    total = sum(_LARGE_TARGETS[split]) * size
    if not total:
        return []
    source = "val" if split == "validation" else split
    pool = [r for r in rooms if r["split"] == source and "destination" in r]
    baseline = {r["layout_sha256"] for r in pool if r["selected"]}
    shapes = range(4, 13)

    def rank(row):
        key = sha256(canonical([master, "large-room", row["record_sha256"]])).digest()
        return row["layout_sha256"] in baseline, key, row["file"], row["index"]

    # Pick one original record per layout, reserving at least one of each
    # shape for every shard before filling the remaining places by rank.
    candidates = [r for r in pool if r["type"] == 1 and r["shape"] in shapes]
    chosen, rest, seen = [], [], set()
    by_shape = Counter()
    for row in sorted(candidates, key=rank):
        layout, shape = row["layout_sha256"], row["shape"]
        if layout in seen:
            continue
        seen.add(layout)
        if (type(row["multi_candidate"]) is not bool or type(row["positions"]) is not int
                or row["positions"] != VIEWPORTS[shape] + row["multi_candidate"]
                or "config_sha256" not in row):
            raise ValueError("invalid large room configuration or viewport count")
        (chosen if by_shape[shape] < size else rest).append(row)
        by_shape[shape] += 1
    if len(chosen) != size * len(shapes) or not len(chosen) <= total <= len(seen):
        raise ValueError(f"insufficient independent large room layouts for {split}")
    chosen.extend(rest[:total - len(chosen)])
    chosen.sort(key=lambda row: row["shape"])

    # Rotate viewpoints and curses independently of the generation seed.
    # Points per viewport sort the requests only; they cannot establish L.
    by_shape.clear()
    result = []
    for row in chosen[shard::size]:
        shape = row["shape"]
        views = VIEWPORTS[shape]
        cycle, view = divmod(by_shape[shape], views)
        by_shape[shape] += 1
        curse = _CURSES[(cycle + shape + shard) % len(_CURSES)]
        result.append((row, [f"curse {curse}", f"view {(view + shard) % views}"]))
    return sorted(result, key=lambda pair: 12 * len(pair[0]["spawn_points"]) // VIEWPORTS[pair[0]["shape"]])


def _large_slots(plain, shard, needed):
    """Space replacements evenly among families 6 and 7, excluding anchors."""
    if not needed:
        return set()
    slots = [i for i in range(plain) if (i + shard) % 8 >= 6]
    if len(slots) < needed:
        raise ValueError("insufficient native slots for large rooms")
    return {slots[(2 * i + 1) * len(slots) // (2 * needed)] for i in range(needed)}


def _companion(family, code):
    # Keep the request times tied to the corresponding measured control
    # series. Combining a control with a barrage must be measured anew.
    x = (200, 440)[code[2] % 2]
    if family == 1:
        return "炸弹", "spawn 4.0.0 220 240", (4, 16, 17, 25)[code[3] % 4]
    if family == 2:
        kind = (30, 153)[code[3] % 2]
        return "靶标", f"spawn 1000.{kind}.0 {x} 370", 8 if x == 200 else (0, 8)[code[4] % 2]
    if family == 3:
        return "落点影", f"spawn 1000.29.0 {x} 370", 8 if x == 200 else (0, 8, 16, 25)[code[3] % 4]
    if family == 4:
        return "水迹", f"spawn 1000.{22 + code[3] % 5}.0 245 270", 8
    if family == 5:
        return "拾取物", f"spawn 5.{('40.7', '57.1')[code[3] % 2]} 250 250", 30
    return ("原版生成点" if family >= 6 else "单路弹体"), None, _TICKS[code[3] % len(_TICKS)]


def _barrage(level, code, commands, *, moving):
    if not level:
        return []
    # Allow space for existing actors. Type/variant diversity is only a
    # planning heuristic: it cannot establish K, N, scale or overlap.
    spawns = [cmd.split()[1] for cmd in commands if cmd.startswith("spawn ")]
    kinds = {triple.rsplit(".", 1)[0] for triple in spawns} | {"9.0"}
    radius = _RADII[level]
    prefix = 1 + len(spawns) + 2 * len(kinds)
    # A four-spawn packed prefix can consume the entire lower endpoint of
    # bin 2. Draw only from the remaining feasible targets in this bin.
    low = max(1, _CENTERS[level] - radius - prefix)
    high = _CENTERS[level] + radius - prefix
    if low > high:
        raise ValueError("world request exceeds its load or command budget")
    count = low + code[5] % (high - low + 1)
    if count > 108 or len(commands) + count > 128:
        raise ValueError("world request exceeds its load or command budget")
    result = []
    stride = _STRIDES[code[6] % len(_STRIDES)]
    for i in range(count):
        y, x = divmod((code[7] + stride * i) % 108, 18)
        x = 115 + 24 * x + code[8 + i % 12] % 9 - 4
        y = 174 + 34 * y + code[20 + i % 12] % 11 - 5
        vx = (1 if i % 2 else -1) if moving else 0
        result.append(f"spawn 9.0.0 {x} {y} {vx} 0")
    return result


def requests(rooms, packed, master, profile):
    """Yield (bin, original template, commands, tick, kind, packed episode or None).

    Packed scenes retain all controls, spawn order, seed, room, split and
    presentation time. All added requests are extra exposures. Their tags
    carry no visibility, dynamic-phase or certification evidence.
    """
    counts = targets(profile)
    shard = PROFILES.index(profile)
    by_split = _anchors(packed, master, shard)
    for split, quotas in counts.items():
        empty, sparse, occupied = _pools(rooms, split, master)
        anchors = by_split[split]
        capacity = sum(quotas[2:])
        if len(anchors) > capacity:
            raise ValueError("packed sources exceed world request slots")
        large = _large_rooms(rooms, split, master, shard)
        assigned = 0
        # Spread the packed rows proportionally over bins 2–6; keep the
        # lower two bins free of large pre-existing batches.
        slot = used = 0
        for level, count in enumerate(quotas):
            families = Counter()
            plain = 0
            packed_count = (slot + count) * len(anchors) // capacity - used if level >= 2 else 0
            replace = _large_slots(count - packed_count, shard, _LARGE_TARGETS[split][level])
            for ordinal in range(count):
                # Retain v1's random stream for direct timing comparisons.
                code = sha256(canonical(["iv-world/1", master, profile, split, level, ordinal])).digest()
                anchor = None
                if level >= 2:
                    slot += 1
                    if slot * len(anchors) // capacity > used:
                        anchor = anchors[used]
                        used += 1
                if anchor is not None:
                    base = {**anchor["template"], "split": split}
                    commands = list(anchor["scene"]["commands"])
                    tick, kind = anchor["scene"]["tick"], f"合并请求 {anchor['number']}"
                    moving = False
                else:
                    family = (plain + shard) % 8
                    plain += 1
                    index = families[family] * len(PROFILES) + shard
                    families[family] += 1
                    if plain - 1 in replace:
                        base, commands = large[assigned]
                        assigned += 1
                        yield level, base, commands, 30, LARGE_ROOM, None
                        continue
                    pool = empty
                    if not level:
                        pool = sparse if family >= 6 else empty
                        kind, extra, tick = "低负载对照", None, _TICKS[code[3] % len(_TICKS)]
                        if family in (1, 2):
                            kind, extra, tick = _companion(5, code)
                        elif family in (3, 4):
                            kind, extra = "单路弹体", f"spawn 9.0.0 {200 + code[2]} 240 0 0"
                    else:
                        kind, extra, tick = _companion(family, code)
                        if family >= 6:
                            pool = sparse if level == 1 else occupied
                    start = sha256(canonical([master, "pool", split, level, family])).digest()
                    base = pool[(index + int.from_bytes(start[:8], "big")) % len(pool)]
                    commands = [f"curse {_CURSES[code[0] % len(_CURSES)]}"]
                    if extra is not None:
                        commands.append(extra)
                    moving = family == 7 or family == 0 and code[1] % 2 == 1
                shots = _barrage(level, code, commands, moving=moving)
                # In the tick-30 controls the original shots are gone before
                # capture. Delay only the suffix, preserving the packed event.
                if shots and tick > 8:
                    if tick > 40 or len(commands) + len(shots) + 1 > 128:
                        raise ValueError("world volley exceeds its time or command budget")
                    commands.append(f"volley {len(shots)}")
                commands.extend(shots)
                yield level, base, commands, tick, kind, anchor
        if used != len(anchors):
            raise ValueError("incomplete packed world requests")
        if assigned != len(large):
            raise ValueError("incomplete large room requests")

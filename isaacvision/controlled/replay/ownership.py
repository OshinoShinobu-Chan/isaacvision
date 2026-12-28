"""Read the private zero-weight tint channel at triangle granularity."""

import struct
from itertools import groupby
from math import isfinite

from ..capture.graphics import records
from ..io import digest

# FUN_0065a2c0, shaders/coloroffset_gold.{vs,fs}: only this exact program
# uses .a as a glint phase and ignores .rgb entirely.
GOLD_SHADERS = ("3119389170ba0960a7af58a0f0c2ef918156e4b34ed6d8cf937f4c827d3bed9c",
         "49e795ec98b8837000aa062a73e4d09e550f77b1c1da7b42d8c11543f356cc6d")
# Keep the exact observed program inside the capture fingerprint. In the
# s.supersecret.20 rock batch the active grid tint and the tag are averaged.
_GRID_SHADER = ("fa8bb8488ef9368fbc683f83155c60fa45d3c6d22817835bb0b2eab6062f9a09",
                "23d172985beb95687d968a4dc4780e074d5a2fe1e6d2b082651b56aaa10e5d47")
_GRID_TINT = struct.pack("<4f", 1., .9, .8, .4) * 3


def _blended_grid_source(shaders, old, new):
    """Recognize a reason to discard the pass, never a primitive owner."""
    if shaders != _GRID_SHADER or old != _GRID_TINT:
        return None
    green, = struct.unpack_from("<f", new, 4)
    if not 2048 < green < 2561:
        return None
    source = round(2 * green - .9)
    if 4097 <= source <= 5120:
        # Rounding only proposes a grid ID. Require all 12 recorded float32
        # values to match the reconstructed midpoint bit for bit.
        expected = struct.pack("<4f", 69.0625, (source + .9) / 2, .7125, .2)
        if new == expected * 3:
            return source
    return None


def _owner(vertex, known, allow_weight):
    r, g, b, weight = vertex
    if not all(map(isfinite, vertex)):
        raise ValueError("nonfinite source tint")
    if r != 137.125:
        return None
    if (b != 0.625 or (weight != 0 and not (allow_weight and 0 <= weight <= 1))
            or not g.is_integer() or int(g) not in known):
        raise ValueError("invalid or active source tint")
    return int(g)


def _triangles(data, count, known, *, allow_weight=False):
    if data is None:
        for _ in range(count):
            yield None
        return
    if data[:3] != (4, 0x1406, 0) or len(data[3]) != count * 48:
        raise ValueError("invalid ColorizeIn layout")
    vertices = struct.iter_unpack("<4f", data[3])
    for a, b, c in zip(vertices, vertices, vertices, strict=True):
        owners = {_owner(v, known, allow_weight) for v in (a, b, c)}
        if len(owners) != 1:
            raise ValueError("one triangle contains mixed source identities")
        yield owners.pop()


def _tint_draws(trace):
    programs = {}
    for kind, data in records(trace):
        if kind == "program":
            pid, stages, attrs = data
            slots = {name: slot for slot, name in attrs}
            if pid in programs or len(slots) != len(attrs) or len(dict(attrs)) != len(attrs):
                raise ValueError("ambiguous tint program")
            programs[pid] = tuple(digest(raw) for _, raw in stages), slots
        elif kind == "draw":
            pid, vertices, arrays = data
            if pid not in programs:
                raise ValueError("unregistered tint program")
            shaders, slots = programs[pid]
            slot = slots.get(b"ColorizeIn")
            tint = arrays.get(slot)
            if slot is not None and (not tint or tint[:3] != (4, 0x1406, 0)):
                raise ValueError("invalid tint control channel")
            # GL texture handles are process-local. Compare the actual geometry
            # and the other attributes of each ordered primitive, including UV.
            yield (shaders, slots, vertices, {k: v for k, v in arrays.items() if k != slot}), tint


def tint_conflicts(clean: bytes, tagged: bytes) -> tuple[int, ...]:
    """Locate tags that overwrite an existing ColorizeIn mix, even if occluded.

    The tagged pass is discarded if this returns anything. Its only use is to
    tell the next capture which sprites to leave completely untouched.
    """
    protect = set()
    for (a, original), (b, recorded) in zip(_tint_draws(clean), _tint_draws(tagged), strict=True):
        if a != b:
            raise ValueError("draw geometry or non-tint attributes differ from control")
        if not original:
            continue
        gold = a[0] == GOLD_SHADERS
        # The engine can reapply the active mix weight after the marker
        # (coloroffset_dogma). Only this disposable pass may read its tag.
        owners = _triangles(recorded, a[2] // 3, range(1, 5121), allow_weight=True)
        for i, owner in enumerate(owners):
            start = 48 * i
            before, after = original[3][start:start+48], recorded[3][start:start+48]
            if owner is None:
                if before == after:
                    continue
                conflict = _blended_grid_source(a[0], before, after)
                if conflict is None:
                    raise ValueError("unexplained color change in tagged pass")
                protect.add(conflict)
                continue
            for old, new in zip(struct.iter_unpack("<4f", before), struct.iter_unpack("<4f", after), strict=True):
                if not all(map(isfinite, old)) or old[0] == 137.125:
                    raise ValueError("reserved source marker in uninstrumented control")
                if (gold or new[3] != 0) and old[3] != new[3]:
                    raise ValueError("unexplained color change in tagged pass")
                if not gold and old[3] != 0:
                    protect.add(owner)
    return tuple(sorted(protect))


def primitive_groups(trace: bytes, entities: list, grid: list | None = None) -> list:
    """Partition *all* triangles. Unmarked ranges stay explicitly unresolved."""
    known = {e.get("source") for e in entities}
    if (not entities or any(type(n) is not int for n in known)
            or known != set(range(1, len(entities)+1)) or len(entities) > 4096):
        raise ValueError("ambiguous frame-local source inventory")
    if grid is not None:
        for cell in grid:
            index = cell.get("index")
            tag = cell.get("source")
            if (type(index) is not int or not 0 <= index < 1024 or type(tag) is not int
                    or tag != 4097 + index or tag in known):
                raise ValueError("ambiguous grid source inventory")
            known.add(tag)
    programs = {}
    groups = {}
    draw = total = 0
    for kind, args in records(trace):
        if kind == "program":
            pid, shaders, attributes = args
            if pid in programs or len(dict(attributes)) != len(attributes):
                raise ValueError("ambiguous program attributes")
            slots = [idx for idx, name in attributes if name == b"ColorizeIn"]
            if len(slots) > 1:
                raise ValueError("multiple source channels")
            programs[pid] = (slots[0] if slots else None,
                             [digest(source) for _, source in shaders])
        if kind != "draw":
            continue
        pid, n, arrays = args
        total += n // 3
        if pid not in programs or total > 65536:
            raise ValueError("unknown program or excessive triangles")
        slot, shaders = programs[pid]
        if slot is not None and slot not in arrays:
            raise ValueError("missing source channel")
        offset = 0
        owners = _triangles(arrays.get(slot), n // 3, known, allow_weight=tuple(shaders) == GOLD_SHADERS)
        for owner, entries in groupby(owners):
            size = sum(1 for _ in entries)
            if owner is None:
                key = f"unresolved-{draw}-{offset}"
            elif owner > 4096:
                key = f"grid-{owner-4097}"
            else:
                key = f"entity-{owner}"
            group = groups.setdefault(key, {"id": key, "source": owner, "ranges": []})
            group["ranges"].append({"draw": draw, "first": offset, "count": size,
                                    "shaders": shaders})
            offset += size
        draw += 1
    return list(groups.values())


def recorded_groups(trace: bytes, obs: dict, snapshot: dict) -> list:
    """Version 1 tagged only entities; version 2 also binds every grid index."""
    version = snapshot.get("source_channels", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unsupported source channels")
    grid = obs.get("grid")
    if (not isinstance(grid, list) or (version == 1 and any("source" in e for e in grid))):
        raise ValueError("missing or unexpected grid sources")
    groups = primitive_groups(trace, obs["entities"], grid if version == 2 else None)
    if "protected_sources" in obs:
        protected = obs["protected_sources"]
        inventory = {e["source"] for e in obs["entities"] + grid}
        if (version != 2 or type(protected) is not list or not protected
                or any(type(n) is not int or n not in inventory for n in protected)
                or protected != sorted(set(protected))
                or set(protected).intersection(g["source"] for g in groups)):
            raise ValueError("invalid protected tint source")
    return groups


def spans(group: dict):
    return tuple((op["draw"], op["first"], op["count"]) for op in group["ranges"])

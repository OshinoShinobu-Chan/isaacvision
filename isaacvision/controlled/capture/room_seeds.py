"""Check the v1.7.9b goto seeds after the room has initialized its stock.

The fresh non-Greed run can consume the award RNG before the first room
update. The readback constrains scene generation only; it cannot label an
item, a price or a room type.
"""

import struct
from bisect import bisect_right

# 007b2070 multiplies a *rounded* float32 by the float at 00b6a198.
_SPAWN_SCALE = float.fromhex("0x1.fffffcp-33")
_GOTO_INDEX = -3


def check_goto_seed(seed: int) -> None:
    """Reject pending destinations that could assert during decoration setup."""
    if type(seed) is not int or not 1 <= seed < 2**31:
        raise ValueError("invalid goto seed")
    # FUN_007b0e80:1145–1163 (007b2639–007b2660). Some backdrops skip
    # this branch, but the destination's actual backdrop is not yet known.
    # A direct start has its own grid index and decoration seed.
    if ((seed + 1) & 0x7fffffff) + _GOTO_INDEX == 0:
        raise ValueError("goto seed 2 can cause a zero decoration RNG seed")


def _advance(value: int) -> int:
    # FUN_007cf800 initializes the local RNG with shifts 5, 9 and 7.
    value ^= value >> 5
    value ^= (value << 9) & 0xffffffff
    return value ^ (value >> 7)


def _stock_roll(initial, kind, subtype):
    # FUN_005b6400 advances once per shuffle step. FUN_007cf800:50–93,
    # 96–215, 217–298, 454–554: the last draw selects a discount only
    # when the preceding one is not divisible by three.
    slots = 6
    if kind in (14, 22):
        steps = 0
    elif kind == 15:
        steps = 7
    elif kind == 2 and 100 <= subtype < 120:
        steps, slots = 10, 8  # two six-entry shuffles
    elif kind in (1, 2, 3, 9):
        # FUN_007b0e80:594–636: fresh, normal save, no shop upgrades.
        steps = 8  # eight-entry shuffle followed by the first-pair choice
    else:
        raise ValueError("unsupported room stock initialization")
    value = initial
    for _ in range(steps + 1):
        value = _advance(value)
    if not value % 3:
        return value, -1
    value = _advance(value)
    return value, value % slots


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _stock_count(points, spawn_seed):
    """Replay the original ordered spawn choices for a fresh goto destination."""
    if type(points) is not list or len(points) > 1024:
        raise ValueError("invalid room spawn points")
    count = 0
    for point in points:
        if (type(point) is not list or len(point) != 3
                or any(type(n) is not int or not -32768 <= n <= 32767 for n in point[:2])
                or type(point[2]) is not list
                or not 1 <= len(point[2]) <= 255):
            raise ValueError("invalid room spawn point")
        # FUN_007b0e80:639–644,935–964 restarts from SpawnSeed and
        # advances once per point, including those with just one entry.
        spawn_seed ^= spawn_seed >> 2
        spawn_seed ^= (spawn_seed << 7) & 0xffffffff
        spawn_seed ^= spawn_seed >> 7
        entries = point[2]
        bounds = []
        total = 0.0
        for entry in entries:
            # All weights in the pinned original catalog are positive and <= 1.
            if (type(entry) is not list or len(entry) != 4
                    or any(type(n) is not int or not 0 <= n <= 65535 for n in entry[:3])
                    or type(entry[3]) is not int or not 0 < entry[3] <= 0x3f800000):
                raise ValueError("invalid room spawn candidate")
            # FUN_007e5840:150–162 and FUN_007e7c20:20–29 use sequential
            # float32 addition, then the first strictly larger cumulative sum.
            weight = struct.unpack("<f", struct.pack("<I", entry[3]))[0]
            total = _f32(total + weight)
            bounds.append(total)
        roll = _f32(_f32(spawn_seed) * _SPAWN_SCALE)
        chosen = bisect_right(bounds, _f32(roll * total))
        if chosen == len(entries):
            raise ValueError("unresolved room spawn choice")
        count += entries[chosen][:2] == [5, 150]
    return count


def check_room_seeds(scene: dict, obs: dict) -> None:
    """Validate a goto readback at capture and again when loading the sealed source."""
    if scene["room"] is None:
        if "shop_setup" in obs:
            raise ValueError("unexpected goto stock outside a destination")
        return
    seed, tick = scene["seed"], scene["tick"]
    check_goto_seed(seed)
    if type(tick) is not int or not 0 <= tick <= 600:
        raise ValueError("invalid goto seed or tick")
    fixed = {"seed": seed, "spawn_seed": seed, "decoration_seed": seed + 1,
             "room_index": _GOTO_INDEX, "difficulty": 0, "tick": tick,
             "frame": 75 + tick, "room_frame": 15 + tick}
    if (any(type(obs.get(k)) is not int or obs[k] != v for k, v in fixed.items())
            or obs.get("greedy") is not False):
        raise ValueError("goto seed or mode mismatch")
    config = obs.get("room_config")
    if (type(config) is not list or len(config) != 10
            or any(type(config[n]) is not int or type(obs.get(k)) is not int or config[n] != obs[k]
                   for n, k in ((0, "type"), (2, "subtype")))):
        raise ValueError("invalid room configuration for seed verification")
    count = _stock_count(config[9], seed)
    award = seed + 2
    if "shop_setup" in obs:
        # FUN_006b6e70:136–139 and FUN_007d03e0:22–44: only the first
        # 5.150 initializes stock; the cursor then wraps after eight items.
        setup = obs["shop_setup"]
        if (type(setup) is not list or len(setup) != 2 or any(type(n) is not int for n in setup)
                or not count or setup[0] != count % 8):
            raise ValueError("unverified room stock cursor")
        award, discount = _stock_roll(award, config[0], config[2])
        if setup[1] != discount:
            raise ValueError("unexpected room stock discount")
    elif count:
        raise ValueError("missing initial room stock")
    if type(obs.get("award_seed")) is not int or obs["award_seed"] != award:
        raise ValueError("unexpected room award seed")

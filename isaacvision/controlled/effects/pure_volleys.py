"""Full-stack controls for stationary, effect-free volleys in two dry rooms.

The ordinary projectile batch proof normalizes varying vertices. These controls
add an independent, unnormalized comparison before allowing the measured tick-8
projection. The usual atlas, layer, wall, HUD and per-source tests still apply.
"""

import re
from types import MappingProxyType

from isaacvision.dataset.replay import ReplayError

from .. import CONFIG
from ..io import canonical, decode, digest, read
from ..planning.room_binding import START_EXPECTED, check_template
from ..replay.draw_templates import draw_signatures
from ..replay.ownership import recorded_groups
from ..replay.validation import matches_json

_TABLE = CONFIG / "pure-shot-geometry.jsonl"
_PIN = "f95e7b348fa1b0a0c585f4441df7286890404ddb68cc64a31ccb91a5cce9ff78"
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"
_COUNTS = (2, 8, 16, 30, 50, 80, 32, 51)
_ENUM = "AL-ENU-01"

# The single-door control and its independently captured empty room have
# a different player anchor and shadow order from the eight new-run controls.
SINGLE_LAYOUT = (13, 9, 10)
SINGLE_STACK = "688f2d171bfe022c4befdc9da52991ad13b861e35d01bb889b0717f09c588224"
_SINGLE_EMPTY = "6ac5bc2cd56b411903d2abc382fe8e6d207df7c7f1f5b76d0f7f4e087e3c6a21"
_SINGLE = MappingProxyType({
    "stack": SINGLE_STACK,
    "shots": 2,
    "sources": "1d6fbf815a372e73f5adafd05552e9720eca88e11b820a5676f78f178f02d10a",
    "materials": "af697eeb90cf7e5bd25200466a627458e4b10a3ac53ed43f7bc1696570c2c0e1",
    "walls": "7f69ce6b3acc95f62ed58a17cf1d29ae8375a7110b38b49eed72bf88d7bcf66d",
    "shadows": "d89eea8cbe40a5f5cbdf459abaaf87c2a09a02b52bf41b2de20fc5704ae5680e",
    "world": "affbcfe42255819f72d5870756e20cd59d83bbbac1304b716ddb40edf7c90c56",
    "rgb": "655f99d1c8c3a5a1938c3820b1aba8240659c9ca717f4d02d135dd5174361ab5",
})


def measurements():
    """Read the new-run table afresh so a changed local pin never selects a stack."""
    try:
        raw = read(_TABLE, 4096)
        if digest(raw) != _PIN:
            raise ValueError("pure volley table digest mismatch")
        rows = [decode(line) for line in raw.splitlines()]
        hashes = {"stack", "sources", "materials", "world", "rgb", "shadows"}
        for row, n in zip(rows, _COUNTS, strict=True):
            if (type(row) is not dict or row.keys() != hashes | {"shots"}
                    or not matches_json(row["shots"], n)
                    or any(type(row[k]) is not str or not re.fullmatch("[0-9a-f]{64}", row[k]) for k in hashes)):
                raise ValueError("invalid pure volley record")
        if (len({row["materials"] for row in rows}) != 1
                or any(len({row[k] for row in rows}) != len(rows) for k in hashes - {"materials"})
                or any(row["rgb"] == _EMPTY for row in rows)):
            raise ValueError("contradictory pure volley records")
        return {row["stack"]: row for row in rows}
    except (OSError, TypeError, ValueError) as exc:
        raise ReplayError("AL-SYS-02", "invalid pure volley calibration") from exc


def find(trace, draws):
    """Look up complete draws, including the shadow pass, immutable uploads and HUD."""
    if type(draws) is not list or len(draws) not in (25, 26):
        return None
    table = (SINGLE_STACK,) if len(draws) == 25 else measurements()
    try:
        stack = digest(canonical(draw_signatures(trace, draws)))
        if stack not in table:
            return None
        from ..capture.segment import draw_groups

        if not matches_json(draws, draw_groups(trace)):
            raise ValueError("inconsistent draw inventory")
        return stack
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_ENUM, "invalid pure volley stack") from exc


def check_sources(stack, trace, draws, obs, groups):
    """Rebind every source, including its initial spawn and measured final pose."""
    if type(stack) is not str or find(trace, draws) != stack:
        raise ReplayError(_ENUM, "unverified pure volley stack")
    sample = _SINGLE if stack == SINGLE_STACK else measurements()[stack]
    try:
        if stack != SINGLE_STACK:
            check_template({"scene": {"seed": 1234567, "stage": None, "room": None, "tick": 8,
                                      "expected": START_EXPECTED}}, obs)
        entities, spawned = obs["entities"], obs["spawned"]
        # Bind the entire observation (including RoomConfig and clocks) and
        # check the per-presentation nonce against its own stream.
        stable = {key: value for key, value in obs.items() if key != "bind_token"}
        if (not matches_json(obs.get("bind_token"), trace[4:68].decode("ascii"))
                or digest(canonical(stable)) != sample["sources"]
                or type(entities) is not list or len(entities) != sample["shots"] + 1
                or type(spawned) is not list or len(spawned) != sample["shots"]
                or not matches_json(groups, recorded_groups(trace, obs, {"source_channels": 2}))):
            raise ValueError("contradictory pure volley sources")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_ENUM, "unverified pure volley sources") from exc


def check_geometry(stack, world):
    """Check the ordered tight boxes for all 21 lanes against the measured stack."""
    if type(stack) is not str:
        raise ReplayError(_ENUM, "invalid pure volley stack")
    sample = _SINGLE if stack == SINGLE_STACK else measurements().get(stack)
    if sample is None or type(world) is not dict or digest(canonical(world)) != sample["world"]:
        raise ReplayError(_ENUM, "unverified pure volley geometry")
    return sample


def check_single_door(proof, world):
    """Recheck the door address, ordered wall strips and shadow contributions for 6A/6B."""
    if (proof.get("pure_stack") != SINGLE_STACK or proof.get("single_door") != (7, 1)
            or {"empty_stack", "empty_props", "projectile_stack"} & proof.keys()
            or any(digest(canonical(proof.get(k))) != _SINGLE[k] for k in ("walls", "shadows"))):
        raise ReplayError("AL-ROOM-02", "conflicting single-door volley evidence")
    check_geometry(proof["pure_stack"], world)


def check_control(stack, world, materials, shadows, replay):
    """Remove all shots and their persistent shadows; retain the player and its shadow."""
    sample = check_geometry(stack, world)
    n = sample["shots"]
    # Includes ordered source, primitive, projected box, native and model
    # contribution masks and counts for each shot and the retained player.
    if (digest(canonical(materials["draws"])) != sample["materials"] or digest(replay.model_rgb) != sample["rgb"]
            or digest(canonical(shadows)) != sample["shadows"]):
        raise ReplayError(_ENUM, "unverified pure volley materials, pixels or shadows")
    controls = [f"d11-t{2 * i}-n2" for i in range(n)]
    controls.extend(f"d0-t{s['first']}-n2" for s in shadows["shadows"] if s["source"] != 1)
    empty = _SINGLE_EMPTY if stack == SINGLE_STACK else _EMPTY
    if digest(replay.without_primitives_rgb(*controls)) != empty:
        raise ReplayError("AL-RPL-02", "pure volley did not restore the empty room")

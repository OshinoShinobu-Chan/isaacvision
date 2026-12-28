"""One controlled new-run series within the seven pilot load strata."""

from ..io import canonical
from .room_binding import START_EXPECTED, START_TEMPLATE

# Use a no-curse, blank-background repeat, keeping the natural rank samples
# and the three paired/special strata intact. All seven use one train layout;
# dropping each round's dynamic position shifts 300..306 to 270..276.
POSITIONS = range(270, 277)
VERSION = "iv-pilot-start/1"
_COUNTS = (1, 6, 13, 22, 35, 57, 81)
_SEED = 1234567
DESTINATION = {"config_stage_id": 0, "stage": "1", "room": "s.default.2"}
_MAPPED_REASON = "isolated_mod_content"


def validate_template(row):
    """Validate one catalog row as the exact original pilot start template."""
    fields = {k: v for k, v in START_EXPECTED.items() if k != "config_stage_id"}
    expected = {**START_TEMPLATE, **fields, "split": "train", "spawn_points": [], "destination": DESTINATION}
    if (type(row) is not dict or row.get("reason") == _MAPPED_REASON
            or canonical({k: row.get(k) for k in expected}) != canonical(expected)):
        raise ValueError("wrong pilot start template")
    return row


def template(inventory):
    """Resolve the exact original configuration, independently of its selection rank."""
    matches = [r for r in inventory["rooms"]
               if (r["file"], r["index"]) == (START_TEMPLATE["file"], START_TEMPLATE["index"])]
    if len(matches) != 1:
        raise ValueError("missing or duplicated pilot start template")
    row, = matches
    return validate_template(row)


def request(number):
    """Return the fixed scene and tags. Actual load and visibility require replay."""
    if type(number) is not int or number not in POSITIONS:
        raise ValueError("unexpected pilot start position")
    choice = number - POSITIONS.start
    # Keep the controls on the floor and the player unobstructed. The two
    # lower rows leave the middle three columns empty for the player.
    points = [(110 + 21 * x, y) for y in (175, 196, 342, 364) for x in range(21)
              if y < 300 or not 9 <= x <= 11]
    points.extend((192, y) for y in (232, 260, 288))
    commands = [f"spawn 9.0.0 {x} {y} 0 0" for x, y in points[:_COUNTS[choice]]]
    scene = {"seed": _SEED, "stage": None, "room": None, "expected": START_EXPECTED.copy(),
             "tick": 16, "commands": commands}
    return scene, [f"世界负载目标 {choice}", START_TEMPLATE["file"], "新局起始房", "第 16 次更新"]


def check(episode):
    """Reject an unrelated layout, partition or scene claiming the new-run path."""
    scene, tags = request(episode.get("number"))
    layout = episode.get("template")
    if (episode.get("split") != "train" or type(layout) is not dict
            or type(layout.get("reason")) is not str or not layout["reason"]
            or layout["reason"] == _MAPPED_REASON
            or canonical(layout) != canonical({**START_TEMPLATE, "reason": layout["reason"]})
            or canonical(episode.get("scene")) != canonical(scene) or episode.get("tags") != tags):
        raise ValueError("invalid pilot start binding")

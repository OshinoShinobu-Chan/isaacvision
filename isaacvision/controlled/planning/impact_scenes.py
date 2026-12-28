"""One preselected presentation per independent world event in the pilot."""

from ..capture.impact import FROZEN, NAMES
from .room_binding import START_EXPECTED

# (event, update). Keep the frozen cutscene in the independent screen
# diagnostic. A late or missing attack fails capture; never advance the
# clock or pick a different actor in response to a validation/test image.
POSITIONS = {
    "train": ((1, 12), (2, 6), (3, 3), (4, 10), (5, 28), (6, 50), (7, 60),
              (2, 18), (6, 43), (3, 4), (4, 12), (5, 28), (1, 12), (7, 58),
              (6, 56), (2, 18)),
    "val": ((6, 50), (2, 18)),
    "test": ((4, 12), (3, 3)),
}
TAG = "显著视觉变化"


def requests(split, blank):
    """Distribute effects over empty layouts of the assigned partition."""
    # Burning Basement occasionally changed pixels between clean passes.
    # Exclude it at planning time, never in response to a sealed attempt.
    stable = [r for r in blank if r["destination"]["stage"] != "1b"]
    if not stable:
        raise ValueError("no stable impact backgrounds")
    for index, (event, tick) in enumerate(POSITIONS[split]):
        base = blank[index % len(blank)]
        if base["destination"]["stage"] == "1b":
            base = next((r for r in stable if r["destination"]["room"] == base["destination"]["room"]),
                        stable[index % len(stable)])
        purpose = "maw" if event == 7 and tick == 60 else "impact"
        tags = [TAG, NAMES[event], base["file"], base["destination"]["room"]]
        yield base, tick, [f"impact {event}"], tags, purpose


def diagnostics(pilot):
    """Copy the world challenges as targeted controls, then add two screen-only poses."""
    for row in pilot:
        if row["tags"][0] == TAG:
            yield row["scene"], [f"诊断 · pilot {row['number']}", *row["tags"]]
    for event in FROZEN:
        scene = {"seed": 1234567, "room": None, "stage": None, "expected": START_EXPECTED.copy(),
                 "commands": [f"impact {event}"], "tick": 0}
        yield scene, ["全屏过场", NAMES[event]]

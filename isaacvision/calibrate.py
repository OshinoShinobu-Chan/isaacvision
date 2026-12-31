"""Check the post-swap X11 frame against a per-render marker in a disposable probe."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import launch
from .probe import SMOKE, version


# Draw only in this separate calibration run. Neither the observation used
# by the environment nor the saved smoke/replay image contains a marker.
_MARKER = """
    if pending then
        local token = (present + 7 * pending.tick) % 8
        Isaac.RenderText("MMMM", 100 + token * 32, 190, 0, 1, 0, 1)
    end
"""


def _locate(frame):
    r, g, b = frame.transpose(2, 0, 1)
    y, x = np.where((g > 175) & (r < 60) & (b < 60))
    if x.size < 12:
        raise ValueError("render marker missing")
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max()), int(x.size)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-local", action="store_true", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wine", default="wine")
    args = parser.parse_args(argv)
    stage = launch._stage

    def diagnostic_stage(root):
        bootstrap = stage(root)
        script = root / "game" / ("resources/scripts/main.lua" if bootstrap
                                 else "mods/isaac_rl_bridge/main.lua")
        source = script.read_text()
        anchor = "    present = present + 1\n"
        if source.count(anchor) != 1:
            raise ValueError("unexpected bridge revision")
        script.write_text(source.replace(anchor, anchor + _MARKER))
        return bootstrap

    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    with patch.object(launch, "_stage", diagnostic_stage):
        with launch.open_game(wine=args.wine, probe=True) as env:
            for _ in range(2):
                for action in [None, *SMOKE, *SMOKE]:
                    if action is None:
                        frame, event = env.reset(seed=12345)
                    else:
                        frame, _, _, _, event = env.step(action)
                        if not event["valid"]:
                            raise ValueError(event["reason"])
                    state = event["state"]
                    rows.append(dict(run=state["run"], tick=state["tick"], present=state["present"],
                                     ready_ns=event["ready_ns"], marker=_locate(frame)))
    for row in rows:
        row["token"] = (row["present"] + 7 * row["tick"]) % 8
    # Isaac.RenderText is expressed in game-screen units. Verify the literal
    # horizontal positions as well as the changing token across two resets.
    print(rows[:8])
    passed = all(abs(row["marker"][0] - (100 + row["token"] * 32) * 2) <= 4
                 and abs(row["marker"][1] - 380) <= 6 for row in rows)
    result = dict(training_eligible=False, sources=version(), passed=passed, rows=rows)
    with (args.output / "report.json").open("x") as f:
        json.dump(result, f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

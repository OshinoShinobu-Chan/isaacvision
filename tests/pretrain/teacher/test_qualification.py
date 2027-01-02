from copy import deepcopy

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.runtime.artifacts import digest, publish
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher import qualification

CFG = load_config(DEFAULT_CONFIG)
RECIPE = load_recipe(CFG.pretrain.recipe)
PLAN = schedule(RECIPE, CFG.pretrain)


def _matches(split):
    rows = []
    for group in qualification.group_weights(RECIPE):
        scenario, _, condition = group.split(".")
        for number in range(2):
            source = f"{split}/{scenario}/{condition}/{number}"
            score = {
                "success": True,
                "completed": 1,
                "reason": "completed",
                "mistakes": 0,
                "steps": 2,
                "recovery": 1,
                "metrics": {},
                "timeout": False,
            }
            rows.append(
                {
                    "key": f"{source}/{group}",
                    "scenario": scenario,
                    "group": group,
                    "source": source,
                    "teachers": ["first", "second"],
                    "sides": [
                        dict(teacher=n, seconds=1.0, qualified=True, score=score)
                        for n in ("first", "second")
                    ],
                }
            )
    return {"bindings": {}, "pairs": rows}


def test_an_independent_confirmation_does_not_switch_the_frozen_winner():
    selected = qualification._table(RECIPE, "selection", _matches("dev"), None)
    kept = qualification._table(RECIPE, "confirmation", _matches("confirm"), selected)
    assert kept["previous"] == digest(selected)
    assert kept["passed"] and not kept["training_eligible"]
    assert set(kept["report"]["selected"].values()) == {"first"}
    handoff = _matches("handoff")
    final = qualification._table(RECIPE, "handoff", handoff, kept)
    assert final["previous"] == digest(kept)
    assert final["report"] == kept["report"] and final["evidence"] == digest(handoff)
    failed = deepcopy(handoff)
    failed["pairs"][0]["sides"][0]["qualified"] = False
    with pytest.raises(ValueError, match="reproduce"):
        qualification._table(RECIPE, "handoff", failed, kept)


def test_mismatched_saved_choice_is_never_applied_to_another_stage(tmp_path, monkeypatch):
    data = _matches("selection")
    table = qualification._table(RECIPE, "selection", data, None)
    monkeypatch.setattr(qualification, "replay_pairs", lambda *a, **kw: data)
    (tmp_path / "selection").mkdir()
    table["report"]["selected"]["pickup.coin.clear"] = "second"
    publish(tmp_path / "selection/table.json", table)
    with pytest.raises(ValueError, match="hash"):
        qualification.audit(CFG, RECIPE, PLAN, tmp_path, {}, through="selection")


def test_dispatch_cannot_write_an_archive_inside_the_game_directory():
    with pytest.raises(ValueError, match="unsafe"):
        qualification.compare(
            CFG, RECIPE, PLAN, CFG.paths.game_dir / "unsafe", "selection", {}, deadline=0
        )

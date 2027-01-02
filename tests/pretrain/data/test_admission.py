"""Check teacher assignment before allocating any production or training resources."""

from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.data.admission import choose
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule


@pytest.fixture
def assignment():
    settings = load_config(DEFAULT_CONFIG).pretrain
    recipe = load_recipe(settings.recipe)
    plan = schedule(recipe, settings)
    trial = next(t for t in plan["train"] if t.case == "coin" and t.layout == "clear_path")
    first = dict(
        public=dict(coins=0, bombs=1, keys=0),
        valid=[True] * 3,
        pixels=dict(
            player=[214, 120],
            coin=[260, 120],
            key=[168, 120],
            rocks=[],
            golden_key=False,
            golden_chest=None,
            enemy=None,
            projectile=None,
            primary="dice",
            backpack=False,
            card=False,
        ),
    )
    run = SimpleNamespace(id="run", binding="version", stage="train", recipe=recipe, plan=plan)
    group = "pickup.coin.clear"
    table = dict(
        run=run.id,
        binding=run.binding,
        selected={group: "direct_fsm"},
        qualified={group: ["direct_fsm", "grid_fsm"]},
    )
    return run, table, dict(trial=trial, key=trial.key, role="teacher", first=first)


def test_select_the_screened_primary_from_visible_evidence(assignment):
    run, table, request = assignment
    group = "pickup.coin.clear"
    assert choose(run, table, request) == dict(teacher="direct_fsm", group=group)
    table["selected"][group] = "grid_fsm"
    assert choose(run, table, request) == dict(teacher="grid_fsm", group=group)


@pytest.mark.parametrize("fault", ["unassigned", "foreign", "invisible"])
def test_assignment_cannot_fall_back_to_another_teacher(assignment, fault):
    run, table, request = assignment
    group = "pickup.coin.clear"
    if fault == "unassigned":
        del table["selected"][group]
    elif fault == "foreign":
        table["selected"][group] = "timing_fsm"
        table["qualified"][group].append("timing_fsm")
    else:
        request["first"]["pixels"]["coin"] = None
    with pytest.raises(ValueError):
        choose(run, table, request)

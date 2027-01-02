from copy import deepcopy

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.data.windows import roster
from isaacvision.pretrain.runtime import budget
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule

CONFIG = load_config(DEFAULT_CONFIG)
SETTINGS = CONFIG.pretrain
RECIPE = load_recipe(SETTINGS.recipe)
PLAN = schedule(RECIPE, SETTINGS)
ZERO = dict(segments=0, steps=0, setup=0, updates=0)


def test_reordered_debug_groups_are_refused_before_starting_a_run(tmp_path):
    path = tmp_path / "reordered.toml"
    lines = SETTINGS.recipe.read_text().splitlines()
    start = lines.index("groups = [") + 1
    lines[start], lines[start + 1] = lines[start + 1], lines[start]
    path.write_text("\n".join(lines) + "\n")
    recipe = load_recipe(path)
    plan = schedule(recipe, SETTINGS)
    assert plan["debug"][0].scenario == "chest"
    with pytest.raises(ValueError, match="debug"):
        budget.allocation(recipe, plan)


def test_binary_routes_consume_the_same_budget_and_refuse_partial_proof(tmp_path):
    data = budget.allocation(RECIPE, PLAN)["stages"]
    for route in (("pause", "resume"), ("train",)):
        previous = ZERO.copy()
        for stage in ("check", "screen", *route, "evaluate"):
            directory = tmp_path / f"{route[0]}-{stage}"
            directory.mkdir()
            tracker = budget.Budget(budget.timestamp(), RECIPE, PLAN, stage, previous, directory)
            for i, key in enumerate(roster(PLAN, stage)):
                tracker.begin(key)
                with pytest.raises(ValueError, match="duplicate"):
                    tracker.begin(key)
                tracker.finish(key, 96, f"{i:064x}")
                with pytest.raises(ValueError, match="repeated"):
                    tracker.finish(key, 1, f"{i:064x}")
            with pytest.raises(ValueError):
                tracker.debit(99)
            for step in data[stage]["updates"]:
                tracker.debit(step)
            row = tracker.record()
            spent = budget.recount(PLAN, stage, row)
            bad = deepcopy(row)
            bad["pending"]["interrupted"] = 0
            with pytest.raises(ValueError):
                budget.recount(PLAN, stage, bad)
            previous = {k: previous[k] + v for k, v in spent.items()}
            assert {k: tracker.totals()[k] for k in ZERO} == previous
        assert (previous["segments"], previous["steps"], previous["updates"]) == (128, 12288, 17)


def test_no_clock_reset_or_oversubscription_between_commands(monkeypatch, tmp_path):
    epoch = dict(monotonic_ns=1, wall_ns=1)
    monkeypatch.setattr(budget, "timestamp", lambda: dict(monotonic_ns=1, wall_ns=1800_000_000_001))
    with pytest.raises(TimeoutError):
        budget.Budget(epoch, RECIPE, PLAN, "check", ZERO, tmp_path)
    monkeypatch.setattr(budget, "timestamp", lambda: epoch)
    with pytest.raises(ValueError, match="insufficient"):
        budget.Budget(epoch, RECIPE, PLAN, "evaluate", dict(ZERO, segments=97), tmp_path)
    with pytest.raises(ValueError, match="insufficient"):
        budget.Budget(epoch, RECIPE, PLAN, "check", dict(ZERO, updates=61), tmp_path)
    with pytest.raises(ValueError, match="backwards"):
        budget.elapsed(dict(epoch, monotonic_ns=2))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("setup", False),
        ("setup", 1),
        ("trace", "wrong"),
        ("trace", "z" * 64),
        ("steps", True),
        ("steps", 1.0),
        ("steps", 0),
        ("steps", 97),
        ("extra", 0),
        ("steps", None),
        ("trace", None),
        ("setup", None),
    ],
)
def test_saved_settlements_are_audited_against_the_registered_plan(field, value):
    tasks = roster(PLAN, "evaluate")
    rows = {
        key: dict(steps=1, setup=len(trial.setup), trace=f"{index:064x}")
        for index, (key, trial) in enumerate(tasks.items())
    }
    record = dict(attempts=rows, updates=[], pending={})
    assert budget.recount(PLAN, "evaluate", record)["steps"] == len(rows)
    first = next(row for row in rows.values() if row["setup"] == 0)
    if value is None:
        del first[field]
    else:
        first[field] = value
    with pytest.raises(ValueError, match="attempt accounting"):
        budget.recount(PLAN, "evaluate", record)


def test_dispatch_during_dashboard_sampling_cannot_produce_a_negative_count(tmp_path):
    from time import monotonic_ns
    from types import SimpleNamespace

    from isaacvision.pretrain.dashboard._protocol import state_bytes
    from isaacvision.pretrain.dashboard.progress import Progress

    ledger = budget.Budget(budget.timestamp(), RECIPE, PLAN, "screen", ZERO, tmp_path)
    original = ledger.totals

    def dispatch():
        prior = original()
        ledger.begin(PLAN["screen"][0].key + ".0")
        return prior

    ledger.totals = dispatch
    run = SimpleNamespace(
        budget=ledger,
        stage="screen",
        history={},
        prior=ZERO,
        recipe=RECIPE,
        plan=PLAN,
        start=budget.timestamp(),
    )
    state = Progress(run).snapshot({})
    state_bytes(state, now_ns=monotonic_ns())
    assert state["pipeline"][0]["count"] == 0
    assert state["segments"] == state["queue"]

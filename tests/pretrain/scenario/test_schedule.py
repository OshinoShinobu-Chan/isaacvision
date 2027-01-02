import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.scenario import schedule as allocation
from isaacvision.pretrain.scenario.recipe import RecipeError, load_recipe
from isaacvision.pretrain.scenario.schedule import (
    SMOKE,
    first_pairs,
    initial_display,
    load_sources,
    read_schedule,
    schedule,
    validate_schedule,
)

SETTINGS = load_config(DEFAULT_CONFIG).pretrain
RECIPE = load_recipe(SETTINGS.recipe)


def test_seed_screen_tests_only_initial_conditions():
    assert initial_display(20171231, cellar=False)
    assert initial_display(139962, cellar=False)
    assert initial_display(12345, cellar=True)
    for value in (235702, 337782, 44987, 1881961420):
        assert not initial_display(value, cellar=False)
        assert not initial_display(value, cellar=True)


def test_selecting_and_looking_up_tasks_does_not_reaudit_or_reconstruct_the_plan(monkeypatch):
    plan = schedule(RECIPE, SETTINGS)

    def unexpected(*args, **kwargs):
        pytest.fail("scheduled tasks should reuse their verified placement and plan")

    monkeypatch.setattr(allocation, "validate_schedule", unexpected)
    monkeypatch.setattr(allocation, "_placement", unexpected)
    for trial in first_pairs(RECIPE, plan):
        scenario, case = trial.binding(RECIPE)
        assert (scenario.name, case.id) == (trial.scenario, trial.case)


def test_same_total_with_the_wrong_case_mix_fails_independent_quota_audit(monkeypatch):
    patterns = allocation._patterns

    def shifted(group, purpose):
        if group.scenario == "move_shoot" and purpose == "train":
            group = replace(group, train=(4, 2))
        yield from patterns(group, purpose)

    monkeypatch.setattr(allocation, "_patterns", shifted)
    with pytest.raises(RecipeError, match="branch allocation"):
        schedule(RECIPE, SETTINGS)


def test_combat_layout_and_side_must_agree_even_if_the_allocator_reverses_them(monkeypatch):
    side = allocation._side

    def reversed_side(name, layout, index, phase):
        direction = side(name, layout, index, phase)
        return -direction if name == "move_shoot" else direction

    monkeypatch.setattr(allocation, "_side", reversed_side)
    with pytest.raises(RecipeError, match="combat side"):
        schedule(RECIPE, SETTINGS)


@pytest.mark.parametrize("seed", (1, 20270102, 2**32 - 1))
def test_sources_are_disjoint_and_goals_share_their_start(seed):
    cfg = replace(SETTINGS, seed=seed)
    p = schedule(RECIPE, cfg)
    assert p == schedule(RECIPE, cfg)
    assert [len(p[key]) for key in SMOKE] == [32, 24, 4, 4, 16]
    assert [len({t.source for t in p[k]}) for k in SMOKE] == [15, 11, 4, 4, 8]
    starts = first_pairs(RECIPE, p)
    assert len(starts) == 8 and len({t.source for t in starts}) == 8
    assert Counter(t.scenario for t in starts) == {g.scenario: 2 for g in RECIPE.smoke.groups}
    assert [t.setup for t in starts if t.scenario == "switch_drop"] == [(), (4, 4, 4, 4, 0)]
    groups = {}
    for purpose, items in p.items():
        for t in items:
            assert t.binding(RECIPE)[0].name == t.scenario
            assert t.manifest()["partition"] == purpose
            groups.setdefault(t.source, []).append(t)
    assert (
        len(groups)
        == len({v[0].seed for v in groups.values()})
        == len({v[0].geometry for v in groups.values()})
    )
    pairs = [v for v in groups.values() if v[0].scenario == "pickup" and len(v) == 2]
    for a, b in pairs:
        assert (
            a.seed == b.seed and a.placement == b.placement and {a.case, b.case} == {"coin", "key"}
        )
    for k in ("selection", "confirmation", "screen"):
        assert (
            len({(t.case, t.layout, t.placement.side) for t in p[k] if t.scenario == "pickup"}) == 8
        )
        assert len({(t.case, t.layout) for t in p[k] if t.scenario == "move_shoot"}) == 8


def test_source_conflict_and_missing_quota_are_fatal():
    p = schedule(RECIPE, SETTINGS)
    first, *other = p["train"]
    reserved = [(first.seed, first.geometry)]
    q = schedule(RECIPE, SETTINGS, reserved=iter(reserved))
    assert all(
        t.seed != first.seed and t.geometry != first.geometry for seq in q.values() for t in seq
    )
    for entry in (
        replace(first, seed=p["policy"][0].seed),
        replace(first, source=p["debug"][0].source),
        replace(first, partition="preview"),
        replace(first, recipe="new"),
    ):
        with pytest.raises(RecipeError):
            validate_schedule(RECIPE, dict(p, train=(entry, *other)))
    with pytest.raises(RecipeError):
        validate_schedule(RECIPE, dict(p, train=tuple(other)))


def test_known_diagnostics_are_excluded_even_with_additional_reservations():
    for extra in ((), [(1, ("ctrl", False, True, False, 240, 240, 0))]):
        plan = schedule(RECIPE, SETTINGS, reserved=extra)
        for trial in (t for part in plan.values() for t in part):
            assert trial.geometry != ("chest", False, False, False, 360, 240, 3)
            assert trial.geometry != ("combat", False, False, True, 360, 320, 4)
    trial, *rest = plan["debug"]
    with pytest.raises(RecipeError, match="diagnostic"):
        validate_schedule(RECIPE, dict(plan, debug=(replace(trial, seed=12345), *rest)))


def test_too_few_unique_grids_fails_offline():
    reserved = (
        (1, ("ctrl", False, False, False, x, y, 0))
        for x in range(240, 401, 40)
        for y in range(200, 321, 40)
    )
    with pytest.raises(RecipeError, match="independent switch_drop"):
        schedule(RECIPE, SETTINGS, reserved=reserved)


def test_schedule_rejects_a_replaced_live_branch_before_returning_the_plan():
    pickup = next(s for s in RECIPE.scenarios if s.name == "pickup")
    cases = tuple(
        replace(case, max_steps=95) if case.id == "coin" else case for case in pickup.cases
    )
    scenarios = tuple(replace(s, cases=cases) if s is pickup else s for s in RECIPE.scenarios)
    with pytest.raises(RecipeError, match="invalid live branch or segment budget"):
        schedule(replace(RECIPE, scenarios=scenarios), SETTINGS)


@pytest.mark.parametrize("branch", ["switch_active", "drop_card"])
def test_live_schedule_requires_permission_for_moving_setup(tmp_path, branch):
    path = tmp_path / "restricted.toml"
    marker = f'id = "{branch}",'
    path.write_text(SETTINGS.recipe.read_text().replace(marker, marker + ' actions = ["Ctrl"],'))
    recipe = load_recipe(path)
    with pytest.raises(RecipeError, match="preparation"):
        schedule(recipe, SETTINGS)


@pytest.mark.parametrize(
    ("original", "substitute", "reason"),
    [
        ('evaluator = "pickup_v1"', 'evaluator = "chest_v1"', "evaluator"),
        ('verb = "pickup", object = "coin"', 'verb = "pickup", object = "bomb"', "public goal"),
        ('verb = "drop", object = "card"', 'verb = "drop", object = "trinket"', "public goal"),
    ],
)
def test_live_registration_only_allows_the_executable_smoke_subset(
    tmp_path, original, substitute, reason
):
    path = tmp_path / "offline.toml"
    path.write_text(SETTINGS.recipe.read_text().replace(original, substitute))
    recipe = load_recipe(path)
    with pytest.raises(RecipeError, match=reason):
        schedule(recipe, SETTINGS)


def test_frozen_plan_is_recomputed_before_dispatch(tmp_path):
    p = read_schedule(RECIPE, SETTINGS)
    record = dict(
        recipe=RECIPE.digest,
        seed=SETTINGS.seed,
        excluded=[],
        partitions={k: [t.manifest() for t in v] for k, v in p.items()},
    )
    file = tmp_path / "allocation.json"
    file.write_text(json.dumps(record))
    assert read_schedule(RECIPE, SETTINGS, file) == p
    alias = tmp_path / "current.json"
    alias.symlink_to(file)
    assert read_schedule(RECIPE, SETTINGS, alias) == p
    record["partitions"]["train"][0]["seed"] = record["partitions"]["screen"][0]["seed"]
    file.write_text(json.dumps(record))
    with pytest.raises(RecipeError, match="deterministic"):
        read_schedule(RECIPE, SETTINGS, alias)


@pytest.mark.parametrize("reader", [load_sources, read_schedule])
def test_ordinary_source_json_duplicate_keys_use_the_last_value(tmp_path, reader):
    plan = schedule(RECIPE, SETTINGS)
    record = dict(
        recipe=RECIPE.digest,
        seed=SETTINGS.seed,
        excluded=[],
        partitions={k: [t.manifest() for t in v] for k, v in plan.items()},
    )
    encoded = json.dumps(record)
    correct = f'"seed": {SETTINGS.seed}'
    wrong = f'"seed": {SETTINGS.seed + 1}'
    path = tmp_path / "sources.json"

    path.write_text(encoded.replace(correct, wrong + ", " + correct, 1))
    result = reader(RECIPE, SETTINGS, path)
    assert (result[0] if reader is load_sources else result) == plan

    path.write_text(encoded.replace(correct, correct + ", " + correct, 1))
    result = reader(RECIPE, SETTINGS, path)
    assert (result[0] if reader is load_sources else result) == plan

    path.write_text(encoded.replace(correct, correct + ", " + wrong, 1))
    with pytest.raises(RecipeError, match="deterministic"):
        reader(RECIPE, SETTINGS, path)


def test_detached_source_manifest_cannot_resolve_into_steam_data(tmp_path, monkeypatch):
    steam_root = tmp_path / "steam-client"
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(steam_root))
    source = steam_root / "userdata" / "file.json"
    source.parent.mkdir(parents=True)
    source.write_text("not JSON")
    alias = tmp_path / "sources.json"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="personal cloud"):
        read_schedule(RECIPE, SETTINGS, alias)


@pytest.mark.parametrize("name", ["sources.json", "recipe.toml"])
def test_external_task_inputs_require_regular_files(tmp_path, name, monkeypatch):
    path = tmp_path / name
    os.mkfifo(path)
    # Fail immediately if a regression would wait for the pipe's writer.
    real_open = os.open

    def checked_open(file, flags, *args, **kwargs):
        if file == path:
            assert flags & os.O_NONBLOCK
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", checked_open)
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("blocking open of a FIFO"))
    with pytest.raises(ValueError, match="ordinary"):
        if path.suffix == ".json":
            read_schedule(RECIPE, SETTINGS, path)
        else:
            load_recipe(path)

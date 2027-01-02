"""Check real offline bindings across the complete versioned recipe."""

import json
from dataclasses import replace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.evaluation import catalog as evaluation
from isaacvision.pretrain.pipeline import preflight as checks
from isaacvision.pretrain.pipeline.preflight import _Registry, preflight
from isaacvision.pretrain.runtime.artifacts import digest
from isaacvision.pretrain.scenario import blueprint
from isaacvision.pretrain.scenario.recipe import RecipeError, load_recipe
from isaacvision.pretrain.teacher import catalog as teachers

RECIPE = load_recipe(load_config(DEFAULT_CONFIG).pretrain.recipe)


def test_preflight_runs_each_implementation_and_keeps_the_offline_boundary(monkeypatch):
    seen = []
    check_rule = checks._check_rule

    def check(entry, evaluator, fixture):
        seen.append((entry["scenario"], entry["case"]))
        return check_rule(entry, evaluator, fixture)

    monkeypatch.setattr(checks, "_check_rule", check)
    report = preflight(RECIPE, "full")
    assert digest(report) == "d21fe1c98a0513e12735fada0e6e5216c8a44910ecc0f4628a9423d6cbf8812b"
    assert report["counts"] == dict(
        skills=32, cases=97, combinations=266, contrasts=22, synthetic_starts=798
    )
    assert not report["training_eligible"]
    assert len(seen) == len(set(seen)) == report["counts"]["cases"]
    assert report["allocation"]["totals"]["committed"] == 19200
    for row in report["entries"]:
        assert row["status"] == "offline_only" and row["qualified_teachers"] == []
        assert row["allowed"][0] == 0
        rule = report["evaluator_checks"][row["rule"]]
        assert rule["positive"] and not rule["negative"] and not rule["wrong_source"]["success"]
        for ex in row["examples"]:
            assert len(ex["first_masks"]) == 2
            assert set(ex["first_masks"]) <= set(row["allowed"])
            assert ex["first_masks"] == [probe["actions"][0] for probe in ex["teacher_checks"]]
    json.dumps(report, allow_nan=False)
    seen.clear()
    smoke = preflight(RECIPE, "smoke")
    assert len(seen) == len(set(seen)) == smoke["counts"]["cases"]
    assert digest(smoke) == "3cabe1970cbcfd39be18ea2db87ddc0be09080ff6ea379f169c9ff11c30f0650"
    assert smoke["counts"]["combinations"] == 24
    assert "allocation" not in smoke


@pytest.mark.parametrize(
    "field",
    [
        {"teachers": ("door_fsm", "direct_fsm")},
        {"public_goal": {"verb": "pickup", "object": "bomb"}},
        {"public_goal": {"verb": "approach", "object": "coin"}},
        {"max_steps": 1},
    ],
)
def test_even_known_but_unrelated_bindings_are_rejected(field):
    pickup = RECIPE.scenarios[18]
    case = replace(pickup.cases[0], **field)
    replacement = replace(pickup, cases=(case, *pickup.cases[1:]))
    altered = replace(
        RECIPE, scenarios=(*RECIPE.scenarios[:18], replacement, *RECIPE.scenarios[19:])
    )
    with pytest.raises(RecipeError):
        preflight(altered, "smoke")


def test_preflight_rejects_ctrl_only_permissions_before_any_moving_setup(tmp_path):
    path = tmp_path / "changed.toml"
    original = load_config(DEFAULT_CONFIG).pretrain.recipe.read_text()
    path.write_text(
        original.replace('id = "switch_active",', 'id = "switch_active", actions = ["Ctrl"],')
    )
    changed = load_recipe(path)
    with pytest.raises(RecipeError, match="permissions"):
        preflight(changed, "smoke")


def test_live_evaluator_must_match_the_registered_scenario_before_dispatch(tmp_path):
    path = tmp_path / "changed.toml"
    original = load_config(DEFAULT_CONFIG).pretrain.recipe.read_text()
    path.write_text(original.replace('evaluator = "pickup_v1"', 'evaluator = "chest_v1"'))
    changed = load_recipe(path)
    with pytest.raises(RecipeError, match="evaluator"):
        preflight(changed, "smoke")


def test_resolved_evaluator_is_executed(monkeypatch):
    def missing(*args):
        raise NotImplementedError("missing rule")

    monkeypatch.setattr(_Registry, "resolve_evaluator", lambda *args: missing)
    with pytest.raises(RecipeError, match="evaluator"):
        preflight(RECIPE, "smoke")


@pytest.mark.parametrize("profile", ["smoke", "full"])
def test_layouts_share_reference_fixtures_but_exercise_each_evaluator(monkeypatch, profile):
    exercise = evaluation.exercise
    resolve = _Registry.resolve_evaluator
    fixtures, checks = [], []

    def reference(*args):
        fixtures.append(args)
        return exercise(*args)

    def evaluator(self, *args):
        evaluate = resolve(self, *args)

        def score(trace):
            checks.append(args)
            return evaluate(trace)

        return score

    monkeypatch.setattr(evaluation, "exercise", reference)
    monkeypatch.setattr(_Registry, "resolve_evaluator", evaluator)
    report = preflight(RECIPE, profile)
    assert len(fixtures) == len(set(fixtures)) == report["counts"]["cases"]
    assert len(checks) == 3 * len(set(checks)) == 3 * report["counts"]["combinations"]


def test_layout_specific_binding_cannot_change_rejection_of_a_foreign_source(monkeypatch):
    resolve = _Registry.resolve_evaluator

    def evaluator(self, name, scenario, case, layout):
        evaluate = resolve(self, name, scenario, case, layout)
        if (scenario, case, layout) != ("pickup", "coin", "detour"):
            return evaluate

        def changed(trace):
            result = evaluate(trace)
            if trace["steps"][-1]["source"][0] == "foreign":
                result["reason"] = "different rejection"
            return result

        return changed

    monkeypatch.setattr(_Registry, "resolve_evaluator", evaluator)
    with pytest.raises(RecipeError, match="layout changed"):
        preflight(RECIPE, "smoke")


def test_preflight_uses_the_checked_bindings_and_validates_each_start_once(monkeypatch):
    resolve = _Registry.resolve_constructor
    validate = blueprint._validate_spec
    audit = teachers.check_public_fields
    resolved, inspected, disclosures = set(), [], []

    def constructor(self, *address):
        assert address not in resolved, "constructor resolved twice"
        resolved.add(address)
        return resolve(self, *address)

    def inspect(start, expected, scenario, branch, layout, distance):
        inspected.append((scenario, branch, layout, distance))
        validate(start, expected, scenario, branch, layout, distance)

    def check(visible):
        disclosures.append(visible)
        audit(visible)

    monkeypatch.setattr(_Registry, "resolve_constructor", constructor)
    monkeypatch.setattr(blueprint, "_validate_spec", inspect)
    monkeypatch.setattr(teachers, "check_public_fields", check)
    report = preflight(RECIPE, "smoke")
    assert len(resolved) == report["counts"]["combinations"]
    assert len(inspected) == len(disclosures) == report["counts"]["synthetic_starts"]
    assert any(distance is not None for *_, distance in inspected)


@pytest.mark.parametrize(
    "leak", ["scenario", "object", "future_hit", "coins", "active_item", "player", "kind"]
)
def test_preflight_rejects_private_fields_before_any_teacher_is_called(monkeypatch, leak):
    project = blueprint.Blueprint.visible

    class Position(int):
        pass

    class Category(str):
        pass

    def disclose(start):
        view = project(start)
        if leak == "scenario":
            view[leak] = "pickup"
        elif leak == "object":
            view["objects"] = (("secret", 3, 7),)
        elif leak == "player":
            x, y = view["player"]
            axis = Position(x)
            axis.private = start
            view["player"] = (axis, y)
        elif leak == "kind":
            (name, x, y), *rest = view["objects"]
            kind = Category(name)
            kind.private = start
            view["objects"] = ((kind, x, y), *rest)
        else:
            view["signals"][leak] = "private"
        return view

    monkeypatch.setattr(blueprint.Blueprint, "visible", disclose)
    monkeypatch.setattr(_Registry, "resolve_teacher", lambda *args: lambda *_: pytest.fail("leak"))
    with pytest.raises(RecipeError, match="private"):
        preflight(RECIPE, "smoke")


def test_preflight_probes_the_actual_start_before_synthetic_recovery(monkeypatch):
    resolve = _Registry.resolve_teacher

    def cold(self, *address):
        candidate = resolve(self, *address)
        warmed = False

        def suggest(visible, *inputs):
            nonlocal warmed
            if visible["signals"].get("recovering"):
                warmed = True
            return candidate(visible, *inputs) if warmed else -1

        return suggest

    monkeypatch.setattr(_Registry, "resolve_teacher", cold)
    with pytest.raises(RecipeError, match="unauthorized action"):
        preflight(RECIPE, "smoke")


def test_preflight_checks_distance_independently_of_the_constructor(monkeypatch):
    scenario = next(s for s in RECIPE.scenarios if s.name == "pickup")
    altered = replace(
        RECIPE,
        scenarios=tuple(
            replace(s, player_distance_tiles=(99, 99)) if s is scenario else s
            for s in RECIPE.scenarios
        ),
    )
    resolve = _Registry.resolve_constructor

    def ignore_distance(self, *address):
        if address[0] == "pickup":
            return lambda replica, **_kwargs: blueprint.construct(*address, replica)
        return resolve(self, *address)

    monkeypatch.setattr(_Registry, "resolve_constructor", ignore_distance)
    with pytest.raises(RecipeError, match="distance"):
        preflight(altered, "smoke")


def test_waiting_forever_is_not_a_teacher_implementation(monkeypatch):
    monkeypatch.setattr(_Registry, "resolve_teacher", lambda *args: lambda *a: 0)
    with pytest.raises(RecipeError, match="teacher"):
        preflight(RECIPE, "smoke")


def test_unsupported_quota_settings_are_not_silently_ignored():
    altered = replace(RECIPE, full=replace(RECIPE.full, max_target_uses_per_round=1))
    with pytest.raises(RecipeError, match="quota"):
        preflight(altered, "full")

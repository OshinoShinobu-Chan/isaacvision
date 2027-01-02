import hashlib
import json
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from isaacvision.models.worldtoken.features import goal_vector
from isaacvision.models.worldtoken.spec import FEATURES
from isaacvision.pretrain.scenario.recipe import RecipeError, load_recipe, validate_bindings

RECIPE_PATH = Path(__file__).resolve().parents[3] / "recipes" / "pretraining.toml"


@pytest.fixture(scope="module")
def recipe():
    return load_recipe(RECIPE_PATH)


def test_recipe_goals_have_stable_distinct_public_encodings(recipe):
    goals = [dict(case.public_goal) for scenario in recipe.scenarios for case in scenario.cases]
    unique = {tuple(sorted(goal.items())): goal for goal in goals}
    assert len(unique) == 70
    encoded = [goal_vector(goal) for goal in unique.values()]
    assert all(vector.shape == (FEATURES,) and vector.dtype == np.float32 for vector in encoded)
    assert len({vector.tobytes() for vector in encoded}) == 70
    assert all(
        np.array_equal(goal_vector(goal), vector)
        for goal, vector in zip(unique.values(), encoded, strict=True)
    )
    vectors = np.asarray([goal_vector(goal) for goal in goals], dtype="<f4")
    assert hashlib.sha256(vectors.tobytes()).hexdigest() == (
        "d13c6c3ede1024a7ec0a15744f9dbb5bc71f0ac37f7018300a6f5556d52db634"
    )


def test_full_expansion_has_exact_coverage_and_order(recipe):
    assert len(recipe.scenarios) == 32
    assert sum(len(scenario.cases) for scenario in recipe.scenarios) == 97
    entries = recipe.expand()
    assert len(set(entries)) == len(entries) == 266
    assert len(recipe.contrasts) == 22
    assert Counter(group.vary for group in recipe.contrasts) == {"goal": 14, "condition": 8}
    assert [(entry.skill, entry.scenario, entry.case, entry.layout) for entry in entries] == [
        (scenario.primary_skill, scenario.name, case.id, layout)
        for scenario in recipe.scenarios
        for case in scenario.cases
        for layout in scenario.layout
    ]
    per_family = [
        (
            sum(
                len(scenario.cases)
                for scenario in recipe.scenarios
                if scenario.primary_skill in skills
            ),
            sum(entry.skill in skills for entry in entries),
        )
        for skills in recipe.families.values()
    ]
    assert per_family == [(16, 58), (7, 28), (18, 52), (21, 48), (20, 40), (15, 40)]
    assert recipe.full.unit == "committed_loss_step"
    assert recipe.full.skill_uniform_fraction == recipe.full.family_uniform_fraction == 0.5


def test_smoke_allocation_is_exact_and_includes_debug_only_case(recipe):
    smoke = recipe.smoke
    assert (
        smoke.max_segments,
        smoke.max_interaction_steps,
        smoke.max_optimizer_updates,
        smoke.max_wall_seconds,
        smoke.max_steps_per_segment,
    ) == (128, 12288, 64, 1800, 96)
    assert smoke.policy_snapshots == ("initial", "short_train")
    expected = {
        "pickup": (("coin", "key"), (4, 4), (3, 3), (2, 2), "solo_coin", "key"),
        "chest": (
            ("ordinary_key", "no_access", "golden_key_only"),
            (3, 3, 2),
            (2, 2, 2),
            (1, 1, 2),
            "no_access",
            "ordinary_key",
        ),
        "switch_drop": (
            ("switch_active", "drop_card"),
            (4, 4),
            (3, 3),
            (2, 2),
            "drop_card",
            "switch_active",
        ),
        "move_shoot": (("strafe", "retreat"), (4, 4), (3, 3), (2, 2), "strafe", "retreat"),
    }
    assert {
        group.scenario: (
            group.cases,
            group.teacher_pairs,
            group.train,
            group.policy_pairs,
            group.debug,
            group.preview,
        )
        for group in smoke.groups
    } == expected
    purpose_counts = (
        2 * sum(sum(group.teacher_pairs) for group in smoke.groups),
        sum(sum(group.train) for group in smoke.groups),
        smoke.debug_segments_per_group * len(smoke.groups),
        smoke.preview_segments_per_group * len(smoke.groups),
        2 * sum(sum(group.policy_pairs) for group in smoke.groups),
    )
    assert purpose_counts == (64, 24, 4, 4, 32)
    assert sum(purpose_counts) == smoke.max_segments
    assert sum(purpose_counts) * smoke.max_steps_per_segment == smoke.max_interaction_steps
    entries = recipe.expand("smoke")
    assert Counter(entry.scenario for entry in entries) == {
        "pickup": 6,
        "chest": 6,
        "switch_drop": 4,
        "move_shoot": 8,
    }
    assert [entry.layout for entry in entries if entry.case == "solo_coin"] == [
        "clear_path",
        "detour",
    ]


def test_inheritance_and_deep_immutability(recipe):
    chest = next(scenario for scenario in recipe.scenarios if scenario.name == "chest")
    ordinary, no_access, golden, _, blast = chest.cases
    assert chest.actions == ("move", "E")
    assert [case.actions for case in (ordinary, no_access, golden)] == [("move",)] * 3
    assert ordinary.teachers == chest.teachers == ("direct_fsm", "grid_fsm")
    assert ordinary.max_steps == chest.max_steps == recipe.defaults.max_steps == 96
    assert blast.actions == chest.actions
    assert blast.teachers == ("bomb_retreat_fsm", "grid_retreat_fsm")
    assert blast.max_steps == 192
    assert blast.public_goal["bomb_limit"] == 1
    no_effect = next(
        scenario for scenario in recipe.scenarios if scenario.name == "stop_after_no_effect"
    )
    assert all(case.loss_scope == "after_visible_no_effect" for case in no_effect.cases)
    with pytest.raises(FrozenInstanceError):
        blast.max_steps = 1
    with pytest.raises(TypeError):
        blast.public_goal["scenario"] = chest.name
    with pytest.raises(TypeError):
        recipe.families["unexpected"] = (1,)
    with pytest.raises(TypeError):
        recipe.defaults.split_percent["train"] = 50


@pytest.mark.parametrize("profile, size, contrasts", [("full", 266, 22), ("smoke", 24, 2)])
def test_json_manifest_is_detached_and_reproducible(recipe, profile, size, contrasts):
    snapshot = recipe.manifest_json(profile)
    manifest = json.loads(snapshot)
    assert snapshot == load_recipe(RECIPE_PATH).manifest_json(profile)
    assert manifest == recipe.manifest(profile)
    assert (
        manifest["digest"] == hashlib.sha256(RECIPE_PATH.read_bytes()).hexdigest() == recipe.digest
    )
    assert len(manifest["entries"]) == size
    assert len(manifest["contrasts"]) == contrasts
    entry = next(item for item in manifest["entries"] if item["case"] == "ordinary_key")
    assert entry["actions"] == ["move"]
    assert entry["player_distance_tiles"] == [2, 5]
    index = entry["contrast_index"]
    assert (
        next(item for item in manifest["contrasts"] if item["index"] == index)["factor"]
        == "key_access"
    )
    entry["public_goal"].clear()
    assert snapshot == recipe.manifest_json(profile)


def test_digest_identifies_the_exact_loaded_snapshot(recipe, tmp_path):
    path = tmp_path / "copy.toml"
    path.write_bytes(RECIPE_PATH.read_bytes() + b"\n# Same data, different source bytes.\n")
    copy = load_recipe(path)
    assert copy.expand() == recipe.expand()
    assert copy.digest != recipe.digest


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("schema_version = 1", "schema_version = 2", "schema_version"),
        ("schema_version = 1", "schema_version = true", "schema_version"),
        ("schema_version = 1", "schema_version = 1\nschema_version = 1", "invalid recipe TOML"),
        ("recipe_id = ", "legacy_recipe_id = ", "missing fields.*recipe_id"),
        ("players = 1", "players = true", "scope.players"),
        ('difficulty = "hard"', 'difficulty = "normal"', "scope.difficulty"),
        ('version = "1.7.9b.J835"', 'version = "1.7.9b"', "scope.version"),
        ("all_achievements = true", 'all_achievements = "true"', "scope.all_achievements"),
        ("max_attempts = 3", "max_attempts = 4", "defaults.max_attempts"),
        ('source = "controlled"', 'source = "external"', "defaults.source"),
        ("train = 80", "train = 81", "split_percent.*sum"),
        ("test = 10", "test = 0", "split_percent.test"),
        ("[1, 2, 3, 4, 5, 6, 7]", "[1, 2, 3, 4, 5, 6, 8]", "families"),
        ("[1, 2, 3, 4, 5, 6, 7]", "[1, 2, 3, 4, 5, 6, 6]", "families"),
        ("[1, 2, 3, 4, 5, 6, 7]", "[true, 2, 3, 4, 5, 6, 7]", "families"),
        ("[1, 2, 3, 4, 5, 6, 7]", "[1, 2, 3, 4, 5, 6]", "families"),
        ("primary_skill = 32", "primary_skill = 33", "primary_skill"),
        ('name = "locate_player"', 'name = "locate_npc"', "scenario\\[0\\].name"),
        ("related_skills = [2, 6]", "related_skills = [1, 6]", "related_skills.*primary"),
        ("related_skills = [2, 6]", "related_skills = [2, 2]", "related_skills.*duplicate"),
        (
            '"player_left", "player_right", "player_above"',
            '"player_left", "player_left", "player_above"',
            "layout.*duplicate",
        ),
        ('id = "drop_trinket"', 'id = "drop_unknown"', "missing branches.*drop_trinket"),
        ('id = "moving_start", setup', 'id = "stationary_start", setup', "cases.*duplicate"),
        ('title = "角色定位"', 'title = "  "', "title"),
        ('reject = "固定朝屏幕中心移动、远离指定物或从未移动"', "reject = []", "reject"),
        ('setup = "近处单一可见钥匙', 'secret = "近处单一可见钥匙', "missing fields.*setup"),
        (
            "public_goal = {empty = true}",
            'public_goal = {empty = true, object = "coin"}',
            "public_goal.*unknown",
        ),
        ("public_goal = {empty = true}", "public_goal = {empty = false}", "public_goal.empty"),
        (
            'verb = "approach", object = "coin"',
            'verb = "approach", object = "enemy"',
            "public_goal.object",
        ),
        (
            'verb = "approach", object = "coin"',
            'verb = "approach", object = "coin", ref_a = 1',
            "public_goal.*ref_a",
        ),
        (
            'verb = "try_open", object = "golden_chest", on_failure = "leave"',
            'verb = "try_open", object = "golden_chest"',
            "public_goal.*on_failure",
        ),
        ("bomb_limit = 1", "bomb_limit = true", "public_goal.bomb_limit"),
        ("key_limit = 0", "key_limit = 1", "public_goal.key_limit"),
        ('direction = "left"', 'direction = "right"', "public_goal.direction"),
        ('actions = ["move"]', 'actions = ["move", "Esc"]', "actions"),
        ('actions = ["move"]', 'actions = ["move", "shoot"]', "actions.*conflict"),
        (
            'id = "move_fire", actions = ["move", "shoot"]',
            'id = "move_fire", actions = ["move", "E"]',
            "actions.*cannot add",
        ),
        (
            'id = "ordinary_key", actions = ["move"]',
            'id = "ordinary_key", actions = ["move", "E"]',
            "actions.*conflict",
        ),
        (
            'teachers = ["direct_fsm", "grid_fsm"]',
            'teachers = ["direct_fsm"]',
            "teachers.*exactly 2",
        ),
        (
            'teachers = ["direct_fsm", "grid_fsm"]',
            'teachers = ["direct_fsm", "direct_fsm"]',
            "teachers.*duplicate",
        ),
        ('evaluator = "relative_approach_v1"', 'evaluator = "direct_fsm"', "teachers.*evaluator"),
        ("max_steps = 192", "max_steps = 193", "max_steps"),
        (
            "player_distance_tiles = [2, 5]",
            "player_distance_tiles = [5, 2]",
            "player_distance_tiles",
        ),
        (
            'loss_scope = "after_visible_no_effect"',
            'loss_scope = "valid_steps"',
            "stop_after_no_effect.loss_scope",
        ),
        (
            'id = "moving_start", setup',
            'id = "moving_start", loss_scope = "after_visible_no_effect", setup',
            "locate_player.cases.*loss_scope",
        ),
        ('"pickup.coin", "pickup.key"', '"pickup.coin", "pickup.unknown"', "unknown scenario.case"),
        ('"pickup.coin", "pickup.key"', '"pickup.coin", "pickup.coin"', "members.*duplicate"),
        (
            '"pickup.coin", "pickup.key"',
            '"pickup.coin", "pickup.battery"',
            "v1 goal comparisons",
        ),
        ('vary = "goal"', 'vary = "goal"\nfactor = "door_state"', "goal contrast"),
        ('factor = "key_access"', 'factor = "active_charge"', "condition factor"),
        ('factor = "key_access"\n', "", "contrast.*factor"),
        (
            'id = "no_access", actions = ["move"], setup',
            'id = "no_access", actions = ["move"], source = "natural", setup',
            "same source type",
        ),
        (
            'id = "no_access", actions = ["move"], setup',
            'id = "no_access", actions = ["move"], max_steps = 80, setup',
            "same budgets and loss scope",
        ),
        (
            'id = "no_access", actions = ["move"], setup',
            'id = "no_access", actions = ["move"], teachers = ["direct_fsm", "other_fsm"], setup',
            "same candidate pool|candidate pool fixed",
        ),
        (
            'members = ["pickup.coin", "pickup.key"]',
            'members = ["pickup.coin", "pickup.key"',
            "invalid recipe TOML",
        ),
        ("max_segments = 128", "max_segments = 129", "profiles.smoke.max_segments"),
        (
            "max_optimizer_updates = 64",
            "max_optimizer_updates = 65",
            "profiles.smoke.max_optimizer_updates",
        ),
        ('"initial", "short_train"', '"short_train", "initial"', "policy_snapshots"),
        ('"initial", "short_train"', '"initial", "initial"', "policy_snapshots"),
        ("teacher_pairs = [3, 3, 2]", "teacher_pairs = [4, 2, 2]", "teacher_pairs"),
        ("train = [3, 3]", "train = [3]", "train.*exactly 2"),
        ("policy_pairs = [2, 2]", "policy_pairs = [true, 2]", "policy_pairs"),
        ("policy_pairs = [1, 1, 2]", "policy_pairs = [true, 1, 2]", "policy_pairs"),
        ("policy_pairs = [1, 1, 2]", "policy_pairs = [1.0, 1, 2]", "policy_pairs"),
        ('debug = "solo_coin"', 'debug = "coin"', "debug"),
        (
            'id = "drop_card", setup',
            'id = "drop_card", max_steps = 97, setup',
            "drop_card.max_steps exceeds",
        ),
        ("family_uniform_fraction = 0.5", "family_uniform_fraction = 0.4", "fractions.*sum"),
        ("skill_uniform_fraction = 0.5", "skill_uniform_fraction = nan", "finite float"),
        ("adaptive_fraction = 0.2", "adaptive_fraction = inf", "finite float"),
        ('include = "all"', 'include = "smoke"', "profiles.full.include"),
        (
            "initial_coverage_segments_per_skill = 32",
            "initial_coverage_segments_per_skill = 1",
            "initial_coverage",
        ),
        (
            "max_target_uses_per_round = 4",
            "max_target_uses_per_round = 5",
            "max_target_uses_per_round",
        ),
        (
            "consecutive_validation_rounds = 2",
            "consecutive_validation_rounds = 1",
            "consecutive_validation_rounds",
        ),
    ],
)
def test_malformed_or_conflicting_recipes_are_rejected(tmp_path, old, new, message):
    source = RECIPE_PATH.read_text(encoding="utf-8")
    assert old in source
    path = tmp_path / "invalid.toml"
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(RecipeError, match=message):
        load_recipe(path)


def test_identical_goal_cannot_vary_actions_with_the_same_authorization(tmp_path):
    source = RECIPE_PATH.read_text(encoding="utf-8")
    modified = source.replace('id = "aligned", setup', 'id = "aligned", actions = ["shoot"], setup')
    path = tmp_path / "conflicting-permissions.toml"
    path.write_text(modified, encoding="utf-8")
    with pytest.raises(RecipeError, match="identical public goal.*different permissions"):
        load_recipe(path)


class _Resolver:
    def __init__(self, available):
        self.available = available

    def resolve_constructor(self, scenario, case, layout):
        if (scenario, case, layout) in self.available:
            return self._constructor

    def resolve_teacher(self, name, scenario, case, layout):
        if (scenario, case, layout) in self.available:
            return self.available[scenario, case, layout][name]

    def resolve_evaluator(self, name, scenario, case, layout):
        if (scenario, case, layout) in self.available:
            return self.available[scenario, case, layout][name]

    def _constructor(self):
        pytest.fail("binding preflight must not construct")

    def _teacher_a(self):
        pytest.fail("binding preflight must not run a teacher")

    def _teacher_b(self):
        pytest.fail("binding preflight must not run a teacher")

    def _evaluator(self):
        pytest.fail("binding preflight must not run the evaluator")


def test_binding_preflight_resolves_the_chosen_profile_without_running_or_admitting(recipe):
    registry = _Resolver({})
    cases = {
        (scenario.name, case.id): (scenario, case)
        for scenario in recipe.scenarios
        for case in scenario.cases
    }
    for entry in recipe.expand("smoke"):
        scenario, case = cases[entry.scenario, entry.case]
        registry.available[entry.scenario, entry.case, entry.layout] = {
            case.teachers[0]: registry._teacher_a,
            case.teachers[1]: registry._teacher_b,
            scenario.evaluator: registry._evaluator,
        }

    validate_bindings(recipe, registry, profile="smoke")
    with pytest.raises(
        RecipeError, match=r"locate_player.stationary_start.player_left: missing constructor"
    ):
        validate_bindings(recipe, registry)
    key = ("pickup", "solo_coin", "clear_path")
    registry.available[key]["direct_fsm"] = False
    registry.available[key]["pickup_v1"] = []
    with pytest.raises(RecipeError) as exc:
        validate_bindings(recipe, registry, profile="smoke")
    assert "pickup.solo_coin.clear_path: missing teacher candidate 'direct_fsm'" in str(exc.value)
    assert "pickup.solo_coin.clear_path: missing evaluator 'pickup_v1'" in str(exc.value)
    registry.available[key]["direct_fsm"] = registry._teacher_b
    registry.available[key]["pickup_v1"] = registry._teacher_b
    with pytest.raises(RecipeError) as exc:
        validate_bindings(recipe, registry, profile="smoke")
    assert "teacher candidates alias one binding" in str(exc.value)
    assert "aliases its evaluator" in str(exc.value)

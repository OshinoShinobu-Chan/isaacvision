"""Resolve and exercise every selected recipe binding without opening a game."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from functools import cache
from itertools import combinations
from typing import NotRequired, TypedDict, cast

from isaacvision.models.worldtoken.actions import ACTION_VERSION

from ..data import quota
from ..evaluation import catalog as evaluation
from ..scenario import blueprint
from ..scenario.permissions import permissions
from ..scenario.recipe import Profile, Recipe, RecipeError, validate_bindings
from ..teacher import catalog as teachers

# These registrations define applicability, not qualification. A known name
# in an unrelated scenario must not become a valid candidate by coincidence.
_CANDIDATES = {
    (
        "direct",
        "grid",
    ): "locate_player move_stop take_or_swap pickup chest buy_or_pass press_button",
    ("combo", "timed_combo"): "combine_inputs",
    ("timing", "feedback"): "input_timing",
    ("wall_follow", "grid"): "detour",
    ("slot", "feedback"): "observe_state use_active use_pocket",
    ("recovery", "grid"): "resume_control",
    ("aim", "predictive_aim"): "aim_fire",
    ("strafe", "predictive_aim"): "move_shoot",
    ("evade", "predictive_evade"): "evade",
    ("two_stage", "feedback"): "prepare_fire cancel_active",
    ("steer", "predictive_aim"): "steer_attack",
    ("charge", "feedback"): "charge_release",
    ("timing", "slot"): "switch_drop",
    ("aim", "grid_aim"): "destroy_prop",
    ("bomb_retreat", "grid_retreat"): "place_bomb chest.blast",
    ("feedback", "grid_recovery"): "stop_after_no_effect",
    ("contact", "grid_contact"): "contribute_or_pass touch_or_pass",
    ("feedback", "grid_contact"): "repeat_or_leave",
    ("door", "grid_door"): "door_state door_interaction choose_door",
    ("exit", "grid_exit"): "descend",
}
_ELIGIBLE = {
    key: frozenset(f"{candidate}_fsm" for candidate in names)
    for names, scenarios in _CANDIDATES.items()
    for key in scenarios.split()
}

# The same target and mask can support several different operations. Bind the
# operation independently of both the TOML and the synthetic candidate.
_INTENTS = {
    "approach": "locate_player",
    "align_stop": "move_stop",
    "strafe_fire": "combine_inputs.move_fire move_shoot.strafe",
    "use_while_moving": "combine_inputs.move_use",
    "use_while_firing": "combine_inputs.fire_use",
    "nudge": "input_timing.tap",
    "approach_stop": "input_timing.hold_release",
    "fire_twice": "input_timing.repress",
    "reach": "detour resume_control",
    "use_if_ready": "observe_state",
    "hit": "aim_fire",
    "retreat_fire": "move_shoot.retreat",
    "avoid": "evade",
    "take_leave": "take_or_swap.pedestal",
    "swap_once": "take_or_swap.replace",
    "use_once": "use_active use_pocket",
    "prepare_fire": "prepare_fire.blue_candle",
    "finish_fire": "prepare_fire.prepared",
    "steer_crosshair": "steer_attack.crosshair",
    "steer_while_moving": "steer_attack.independent",
    "charge_release": "charge_release",
    "prepare_cancel": "cancel_active.start_ready",
    "cancel": "cancel_active.start_prepared",
    "switch": "switch_drop.switch_active",
    "drop": "switch_drop.drop_card switch_drop.drop_trinket",
    "pickup": "pickup.coin pickup.key pickup.bomb_pickup pickup.battery",
    "empty": "pickup.solo_coin descend.undirected",
    "try_pickup": "pickup.heart_missing pickup.heart_full pickup.heart_jar stop_after_no_effect.pickup",
    "try_open": "chest.ordinary_key chest.no_access chest.golden_key_only stop_after_no_effect.chest",
    "open": "chest.contact",
    "blast_open": "chest.blast",
    "destroy": "destroy_prop",
    "try_place": "place_bomb stop_after_no_effect.bomb",
    "buy_once": "buy_or_pass.buy_coin buy_or_pass.buy_health",
    "buy_if_affordable": "buy_or_pass.affordable buy_or_pass.over_budget",
    "pass": (
        "buy_or_pass.pass_coin buy_or_pass.pass_health contribute_or_pass.pass_beggar "
        "contribute_or_pass.pass_donation contribute_or_pass.pass_slot "
        "contribute_or_pass.pass_restock touch_or_pass.pass_blood touch_or_pass.pass_spikes"
    ),
    "give_once": (
        "contribute_or_pass.give contribute_or_pass.donate "
        "contribute_or_pass.play contribute_or_pass.restock"
    ),
    "touch_once": "touch_or_pass.blood_once touch_or_pass.sacrifice_once",
    "use_twice": "repeat_or_leave.again",
    "use_once_leave": "repeat_or_leave.leave",
    "cross_if_open": "door_state.open door_state.closed door_state.locked",
    "approach_if_locked": "door_state.approach_locked door_state.skip_closed",
    "cross": "door_interaction.open choose_door",
    "unlock_cross": "door_interaction.unlock",
    "press_if_needed": "press_button",
    "enter": "descend.directed",
}
_VERB = {ref: verb for verb, refs in _INTENTS.items() for ref in refs.split()}


class _ManifestEntry(TypedDict):
    scenario: str
    case: str
    layout: str
    skill: int
    evaluator: str
    public_goal: dict[str, object]
    actions: list[str]
    teachers: list[str]
    max_steps: int
    contrast_index: int | None
    allowed: NotRequired[list[int]]
    examples: NotRequired[list[dict[str, object]]]
    rule: NotRequired[str]
    status: NotRequired[str]
    qualified_teachers: NotRequired[list[str]]


class _ManifestContrast(TypedDict):
    members: list[str]
    vary: str
    factor: str | None


class _Registry:
    def __init__(self) -> None:
        # The built-in event catalog is layout-independent. Keep the binding local to this audit.
        self._rules = cache(evaluation.resolve)

    def resolve_constructor(self, scenario, case, layout):
        return blueprint.resolve_constructor(scenario, case, layout)

    def resolve_teacher(self, name, scenario, case, layout):
        names = _ELIGIBLE.get(f"{scenario}.{case}", _ELIGIBLE.get(scenario, ()))
        if name in names:
            return teachers.resolve(name)

    def resolve_evaluator(self, name: str, scenario: str, case: str, layout: str):
        return self._rules(scenario, case, name)


def _reference(entry: _ManifestEntry):
    args = entry["scenario"], entry["case"], entry["evaluator"]
    result = evaluation.exercise(*args)
    rules = result["rules"]
    ref = ".".join(args[:2])
    goal = entry["public_goal"]
    if (
        goal.get("verb", "empty") != _VERB.get(ref, _VERB.get(args[0]))
        or (not goal.get("empty") and goal["object"] != rules["target_kind"])
        or set(rules["actions"]) != set(entry["actions"])
        or rules["max_steps"] != entry["max_steps"]
    ):
        raise RecipeError(f"goal, permissions or budget disagree with independent rule: {args}")
    return result


def _check_rule(entry: _ManifestEntry, evaluator, result: dict):
    args = entry["scenario"], entry["case"], entry["evaluator"]
    example = deepcopy(result["traces"]["positive"])
    example["steps"][-1]["source"] = ["foreign", "run", "fragment"]
    try:
        for name in ("positive", "negative"):
            actual = evaluator(deepcopy(result["traces"][name]))
            if actual != result["results"][name]:
                raise RecipeError(f"resolved evaluator disagrees with {name} fixture: {args}")
        splice = evaluator(example)
    except (NotImplementedError, TypeError, KeyError) as exc:
        raise RecipeError(f"invalid evaluator: {args}") from exc
    if splice["success"]:
        raise RecipeError(f"failed negative or source isolation check: {args}")
    return splice


def _check_contrasts(contrasts: list[_ManifestContrast], layouts):
    for comparison in contrasts:
        groups = [layouts[k] for k in comparison["members"]]
        for left, right in combinations(groups, 2):
            if left.keys() != right.keys():
                raise RecipeError("unmatched contrast layouts")
            for key, start in left.items():
                other = right[key]
                if comparison["vary"] == "goal":
                    if start != other:
                        raise RecipeError("goal contrast changed the initial state")
                    continue
                first, second = asdict(start), asdict(other)
                changed = {field for field in first if first[field] != second[field]}
                if changed != {comparison["factor"]} or start.visible() == other.visible():
                    raise RecipeError("condition contrast must change only its visible factor")


def preflight(recipe: Recipe, profile: Profile) -> dict:
    """Return a deterministic, JSON-compatible audit including independent counterexamples.

    Each replica is a synthetic grid. The scored examples are separate normalized
    event fixtures, never a claim about the success of a candidate on that grid.
    """
    bindings = validate_bindings(recipe, _Registry(), profile=profile)
    distances = {scenario.name: scenario.player_distance_tiles for scenario in recipe.scenarios}
    report = recipe.manifest(profile)
    # Recipe.manifest flattens the selected cases and contrasts into detached JSON rows.
    entries = cast(list[_ManifestEntry], report["entries"])
    contrasts = cast(list[_ManifestContrast], report["contrasts"])
    fixtures, authority, checked, allowed = {}, {}, {}, {}
    layouts = defaultdict(dict)
    for entry in entries:
        address = entry["scenario"], entry["case"], entry["layout"]
        ref = ".".join(address[:2])
        build, evaluator, candidates = bindings[address]
        goal = entry["public_goal"]
        if ref not in fixtures:
            fixtures[ref] = _reference(entry)
            allowed[ref] = permissions(entry["actions"])
            key = tuple(sorted(goal.items()))
            if authority.setdefault(key, allowed[ref]) != allowed[ref]:
                raise RecipeError("one public goal exposes different task permissions")
        # A different layout may resolve a different evaluator. Exercise that binding too.
        if checked.get(ref) is not evaluator:
            fixture = fixtures[ref]
            splice = _check_rule(entry, evaluator, fixture)
            if fixture.setdefault("wrong_source", splice) != splice:
                raise RecipeError(f"layout changed an independent rule: {address}")
            checked[ref] = evaluator
        masks = allowed[ref]
        examples: list[dict[str, object]] = []
        for replica in range(3):
            try:
                start = build(replica)
                blueprint.validate_start(start, *address, distances[address[0]])
                visible = start.visible()
                teachers.check_public_fields(visible)
            except ValueError as exc:
                raise RecipeError(f"invalid construction {address}: {exc}") from exc
            layouts[ref][address[2], replica] = start
            probes = []
            for candidate in candidates:
                try:
                    probe = teachers.exercise(candidate, visible, goal, masks)
                except (ValueError, TypeError, NotImplementedError) as exc:
                    raise RecipeError(f"invalid teacher {address}: {exc}") from exc
                if not probe["passed"]:
                    raise RecipeError(f"teacher failed visible response checks: {probe['issues']}")
                probes.append(probe)
            shared = entry["contrast_index"]
            owner = ref if shared is None else f"contrast-{shared}"
            examples.append(
                dict(
                    replica=replica,
                    source_group=f"synthetic/{owner}/{address[2]}/{replica}",
                    start=asdict(start),
                    first_masks=[probe["actions"][0] for probe in probes],
                    teacher_checks=probes,
                )
            )
        entry.update(
            allowed=list(masks),
            examples=examples,
            rule=ref,
            status="offline_only",
            qualified_teachers=[],
        )
    _check_contrasts(contrasts, layouts)
    report.update(
        validation="offline_synthetic",
        training_eligible=False,
        versions={
            "construction": "grid_v1",
            "teacher": teachers.VERSION,
            "actions": ACTION_VERSION,
            "evaluation": "event_catalog_v1",
        },
        evaluator_checks=fixtures,
        counts={
            "skills": len({entry["skill"] for entry in entries}),
            "cases": len(fixtures),
            "combinations": len(entries),
            "contrasts": len(contrasts),
            "synthetic_starts": sum(map(len, layouts.values())),
        },
    )
    if profile == "full":
        feedback = {
            fixture["branch"]: fixture["results"]
            for fixture in fixtures.values()
            if fixture["scenario"] == "stop_after_no_effect"
        }
        try:
            report["allocation"] = quota.exercise(recipe, feedback)
        except ValueError as exc:
            raise RecipeError(f"invalid quota configuration: {exc}") from exc
    return report

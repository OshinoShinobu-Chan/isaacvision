"""Load and preflight the versioned pretraining recipe without a game instance."""

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from inspect import ismethod
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NoReturn, Protocol, TypeVar, cast

from isaacvision.config.paths import open_regular, resolve_nonprivate_path
from isaacvision.models.worldtoken.goals import goal_parts

Profile = Literal["smoke", "full"]
_T = TypeVar("_T")
_H = TypeVar("_H", bound=Hashable)

_SCHEMA_VERSION = 1
_RECIPE_ID = "isaacvision_pretrain_32_v1"
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*")
_ACTION_GROUPS = frozenset({"move", "shoot", "Space", "Ctrl", "Q", "E"})
_FAMILIES = {
    "基础操控与感知": tuple(range(1, 8)),
    "基础战斗": tuple(range(8, 11)),
    "道具与物品操作": tuple(range(11, 19)),
    "资源收集与环境交互": tuple(range(19, 24)),
    "消费与特殊实体交互": tuple(range(24, 28)),
    "房间与楼层交互": tuple(range(28, 33)),
}
_SKILL_COUNT = sum(map(len, _FAMILIES.values()))

# Stable constructor branch IDs and layout counts for the v1 coverage contract.
_COVERAGE = (
    ("locate_player", "stationary_start moving_start", 4),
    ("move_stop", "short long", 8),
    ("combine_inputs", "move_fire move_use fire_use", 4),
    ("input_timing", "tap hold_release repress", 2),
    ("detour", "single_block corner", 4),
    ("observe_state", "ready not_ready", 2),
    ("resume_control", "blocked after_action", 2),
    ("aim_fire", "aligned offset", 4),
    ("move_shoot", "strafe retreat", 4),
    ("evade", "straight pursuit crossing", 4),
    ("take_or_swap", "pedestal replace", 2),
    ("use_active", "ready_stationary ready_moving", 2),
    ("prepare_fire", "blue_candle prepared", 4),
    ("steer_attack", "crosshair independent", 4),
    ("charge_release", "near far", 4),
    ("cancel_active", "start_ready start_prepared", 4),
    ("use_pocket", "card pill rune", 2),
    ("switch_drop", "switch_active drop_card drop_trinket", 2),
    ("pickup", "coin key solo_coin bomb_pickup battery heart_missing heart_full heart_jar", 2),
    ("chest", "ordinary_key no_access golden_key_only contact blast", 2),
    ("destroy_prop", "fire poop", 2),
    ("place_bomb", "ordinary_bomb no_bomb golden_bomb", 4),
    ("stop_after_no_effect", "pickup chest bomb", 2),
    ("buy_or_pass", "buy_coin pass_coin affordable over_budget buy_health pass_health", 2),
    (
        "contribute_or_pass",
        "give pass_beggar donate pass_donation play pass_slot restock pass_restock",
        2,
    ),
    ("touch_or_pass", "blood_once pass_blood sacrifice_once pass_spikes", 2),
    ("repeat_or_leave", "again leave", 2),
    ("door_state", "open closed locked approach_locked skip_closed", 4),
    ("door_interaction", "open unlock", 2),
    ("press_button", "single already_pressed", 2),
    ("choose_door", "left right up down", 2),
    ("descend", "directed undirected", 2),
)
_EMPTY_GOALS = frozenset({"pickup.solo_coin", "descend.undirected"})
_REQUIRED_ACTIONS = {
    "strafe_fire": "move shoot",
    "use_while_moving": "move Space",
    "use_while_firing": "shoot Space",
    "fire_twice": "shoot",
    "use_if_ready": "move Space",
    "hit": "shoot",
    "retreat_fire": "move shoot",
    "prepare_fire": "Space shoot",
    "finish_fire": "shoot",
    "steer_crosshair": "Space shoot",
    "steer_while_moving": "move shoot",
    "charge_release": "shoot",
    "prepare_cancel": "Space",
    "cancel": "Space",
    "switch": "Ctrl",
    "drop": "Ctrl",
    "blast_open": "move E",
    "destroy": "shoot",
    "try_place": "move E",
}
# The v1 scenario envelope includes these groups even though the goal does not require them.
_OPTIONAL_ACTIONS = {
    "nudge": "shoot",
    "approach_stop": "shoot",
    "prepare_cancel": "shoot",
    "cancel": "shoot",
    "finish_fire": "Space",
    "steer_while_moving": "Space",
}
_CONDITION_CONTRASTS = {
    "active_charge": "observe_state.ready observe_state.not_ready",
    "heart_capacity": "pickup.heart_missing pickup.heart_full pickup.heart_jar",
    "key_access": "chest.ordinary_key chest.no_access chest.golden_key_only",
    "bomb_supply": "place_bomb.ordinary_bomb place_bomb.no_bomb place_bomb.golden_bomb",
    "displayed_coin_price": "buy_or_pass.affordable buy_or_pass.over_budget",
    "door_state": "door_state.open door_state.closed door_state.locked",
    "door_lock": "door_state.approach_locked door_state.skip_closed",
    "button_state": "press_button.single press_button.already_pressed",
}
_GOAL_CONTRASTS = frozenset(
    frozenset(pair.split())
    for pair in (
        "pickup.coin pickup.key",
        "prepare_fire.blue_candle cancel_active.start_ready",
        "prepare_fire.prepared cancel_active.start_prepared",
        "buy_or_pass.buy_coin buy_or_pass.pass_coin",
        "buy_or_pass.buy_health buy_or_pass.pass_health",
        "contribute_or_pass.give contribute_or_pass.pass_beggar",
        "contribute_or_pass.donate contribute_or_pass.pass_donation",
        "contribute_or_pass.play contribute_or_pass.pass_slot",
        "contribute_or_pass.restock contribute_or_pass.pass_restock",
        "touch_or_pass.blood_once touch_or_pass.pass_blood",
        "touch_or_pass.sacrifice_once touch_or_pass.pass_spikes",
        "repeat_or_leave.again repeat_or_leave.leave",
        "choose_door.left choose_door.right",
        "choose_door.up choose_door.down",
    )
)


class RecipeError(ValueError):
    """A recipe or binding error with the relevant field or unresolved reference.

    Notes:
        File-system errors propagate separately.

    Attributes:
        args (tuple): The validation message.
    """


@dataclass(frozen=True, slots=True)
class Scope:
    """The game scope supported by this recipe version.

    Notes:
        Scope is a requirement; loading it does not verify a running game.

    Attributes:
        game (str): Repentance release family.
        version (str): Required game version.
        players (int): Required player count.
        character (int): Required character number.
        difficulty (str): Required difficulty.
        all_achievements (bool): Whether full unlocks are required.
    """

    game: str
    version: str
    players: int
    character: int
    difficulty: str
    all_achievements: bool


@dataclass(frozen=True, slots=True)
class Defaults:
    """Default construction, sampling and split parameters.

    Notes:
        The split is by source group. The smoke profile uses separate sources per purpose.

    Attributes:
        source (str): Starting-state source, controlled or natural.
        max_attempts (int): Maximum pre-start construction attempts per planned start.
        max_steps (int): Default maximum task interaction steps per segment.
        loss_scope (str): Default mask for steps eligible for supervision.
        case_distribution (str): Case-selection distribution.
        layout_distribution (str): Layout-selection distribution.
        split_unit (str): Unit for formal source isolation.
        split_percent (Mapping[str, int]): Immutable train, validation and test percentages.
    """

    source: str
    max_attempts: int
    max_steps: int
    loss_scope: str
    case_distribution: str
    layout_distribution: str
    split_unit: str
    split_percent: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class Case:
    """One scenario branch with its effective construction and execution settings.

    Notes:
        Only public_goal is suitable for the public target interface. Text is audit metadata.

    Attributes:
        id (str): Branch identifier, unique within the scenario.
        public_goal (Mapping[str, object]): Immutable v1 static public goal.
        actions (tuple[str, ...]): Effective permissible action groups; release is implicit.
        teachers (tuple[str, ...]): Two distinct candidate registry names.
        max_steps (int): Maximum task interaction steps per segment.
        source (str): Effective starting-state source.
        max_attempts (int): Effective pre-start construction attempt limit.
        loss_scope (str): Effective mask for steps eligible for supervision.
        setup (str): Required starting-state conditions for auditing.
        evidence (str): Required outcome evidence for auditing.
    """

    id: str
    public_goal: Mapping[str, object]
    actions: tuple[str, ...]
    teachers: tuple[str, ...]
    max_steps: int
    source: str
    max_attempts: int
    loss_scope: str
    setup: str
    evidence: str


@dataclass(frozen=True, slots=True)
class Scenario:
    """The single primary scenario for a pretraining skill.

    Notes:
        Cases may narrow action groups and replace candidate teachers within v1 rules.

    Attributes:
        primary_skill (int): Unique primary skill number, 1 through 32.
        name (str): Stable constructor identifier.
        title (str): Display title.
        layout (tuple[str, ...]): Ordered permissible layout identifiers.
        teachers (tuple[str, ...]): Two default candidate registry names.
        evaluator (str): Independent evaluator registry name.
        actions (tuple[str, ...]): Permissible action groups before case overrides.
        cases (tuple[Case, ...]): Ordered branches with inherited values already resolved.
        related_skills (tuple[int, ...]): Cross-references for reporting only.
        max_steps (int): Scenario interaction step limit before case overrides.
        source (str): Scenario starting-state source before case overrides.
        max_attempts (int): Scenario construction attempt limit before case overrides.
        loss_scope (str): Scenario supervision mask before case overrides.
        player_distance_tiles (tuple[int, int] | None): Inclusive tile bounds if specified.
        reject (str): Rejection criteria for auditing.
    """

    primary_skill: int
    name: str
    title: str
    layout: tuple[str, ...]
    teachers: tuple[str, ...]
    evaluator: str
    actions: tuple[str, ...]
    cases: tuple[Case, ...]
    related_skills: tuple[int, ...]
    max_steps: int
    source: str
    max_attempts: int
    loss_scope: str
    player_distance_tiles: tuple[int, int] | None
    reject: str


@dataclass(frozen=True, slots=True)
class Contrast:
    """An ordered group of comparable branches.

    Notes:
        Declared comparisons require shared source grouping and live start verification.

    Attributes:
        vary (str): Whether only the goal or only a named setup condition may change.
        members (tuple[str, ...]): Qualified scenario.case branch references.
        factor (str | None): Setup factor; absent for a goal contrast.
    """

    vary: str
    members: tuple[str, ...]
    factor: str | None


@dataclass(frozen=True, slots=True)
class SmokeGroup:
    """Exact per-case quotas and development cases for one smoke group.

    Notes:
        Vectors are indexed by cases. Teacher and policy quotas count pairs, not segments.

    Attributes:
        name (str): Display label.
        scenario (str): Scenario identifier.
        cases (tuple[str, ...]): Ordered screened, trained and evaluated branches.
        teacher_pairs (tuple[int, ...]): Teacher screening pairs per branch.
        train (tuple[int, ...]): Training segments per branch.
        policy_pairs (tuple[int, ...]): Policy snapshot pairs per branch.
        debug (str): Branch for the independent debugging segment.
        preview (str): Branch for the independent preview segment.
    """

    name: str
    scenario: str
    cases: tuple[str, ...]
    teacher_pairs: tuple[int, ...]
    train: tuple[int, ...]
    policy_pairs: tuple[int, ...]
    debug: str
    preview: str


@dataclass(frozen=True, slots=True)
class SmokeProfile:
    """The bounded smoke profile and its allocation by group.

    Notes:
        Caps cover the entire run. Purposes must use disjoint sources at runtime.

    Attributes:
        max_segments (int): Total segment cap.
        max_interaction_steps (int): Total task interaction step cap.
        max_optimizer_updates (int): Total optimizer update cap.
        max_wall_seconds (int): Wall-clock cap.
        max_steps_per_segment (int): Interaction step cap for any smoke segment.
        teacher_pairs_per_group (int): Number of screening pairs in every group.
        train_segments_per_group (int): Number of training segments in every group.
        debug_segments_per_group (int): Number of debug segments in every group.
        preview_segments_per_group (int): Number of preview segments in every group.
        policy_pairs_per_group (int): Number of policy pairs in every group.
        policy_snapshots (tuple[str, ...]): Ordered snapshots in each policy pair.
        groups (tuple[SmokeGroup, ...]): The four smoke groups in declaration order.
    """

    max_segments: int
    max_interaction_steps: int
    max_optimizer_updates: int
    max_wall_seconds: int
    max_steps_per_segment: int
    teacher_pairs_per_group: int
    train_segments_per_group: int
    debug_segments_per_group: int
    preview_segments_per_group: int
    policy_pairs_per_group: int
    policy_snapshots: tuple[str, ...]
    groups: tuple[SmokeGroup, ...]


@dataclass(frozen=True, slots=True)
class FullProfile:
    """Sampling targets for the full recipe.

    Notes:
        A separate run budget and authorization are required for full training.

    Attributes:
        include (str): Selection rule for scenario coverage.
        unit (str): Accounting unit of the sampler.
        skill_uniform_fraction (float): Initial share distributed uniformly across skills.
        family_uniform_fraction (float): Initial share distributed uniformly across families.
        initial_coverage_segments_per_skill (int): Segment target for initial coverage.
        max_target_uses_per_round (int): Maximum loss uses of any one target step per round.
        adaptive_fraction (float): Maximum share available to rebalance toward weak skills.
        max_share_multiplier (float): Cap relative to a skill's initial share.
        consecutive_validation_rounds (int): Minimum consecutive rounds before adjustment.
    """

    include: str
    unit: str
    skill_uniform_fraction: float
    family_uniform_fraction: float
    initial_coverage_segments_per_skill: int
    max_target_uses_per_round: int
    adaptive_fraction: float
    max_share_multiplier: float
    consecutive_validation_rounds: int


@dataclass(frozen=True, slots=True)
class Expansion:
    """One branch/layout combination in an offline construction manifest.

    Notes:
        One combination does not imply one segment, feasible placement or a qualified teacher.

    Attributes:
        skill (int): Primary skill for accounting.
        scenario (str): Constructor identifier.
        case (str): Branch identifier.
        layout (str): Layout identifier.
    """

    skill: int
    scenario: str
    case: str
    layout: str


@dataclass(frozen=True, slots=True)
class Recipe:
    """A frozen pretraining recipe with all internal references checked.

    Notes:
        A loaded recipe has not passed registry binding or any live execution gate.

    Attributes:
        schema_version (int): Supported TOML schema version.
        recipe_id (str): Identity of the versioned scope and allocation contract.
        digest (str): SHA-256 hex digest of the exact TOML bytes loaded.
        scope (Scope): Required game scope.
        defaults (Defaults): Shared immutable defaults.
        families (Mapping[str, tuple[int, ...]]): Immutable primary skill membership.
        scenarios (tuple[Scenario, ...]): All primary scenarios in declaration order.
        contrasts (tuple[Contrast, ...]): All declared comparison groups.
        smoke (SmokeProfile): Exact bounded smoke allocations.
        full (FullProfile): Full coverage and sampling parameters.
    """

    schema_version: int
    recipe_id: str
    digest: str
    scope: Scope
    defaults: Defaults
    families: Mapping[str, tuple[int, ...]]
    scenarios: tuple[Scenario, ...]
    contrasts: tuple[Contrast, ...]
    smoke: SmokeProfile
    full: FullProfile

    def selected_cases(self, profile: Profile) -> tuple[tuple[Scenario, Case], ...]:
        """List the profile's distinct branches in declaration order."""
        if profile == "full":
            return tuple((scenario, case) for scenario in self.scenarios for case in scenario.cases)
        branches = {
            (scenario.name, case.id): (scenario, case)
            for scenario in self.scenarios
            for case in scenario.cases
        }
        return tuple(
            branches[group.scenario, case_id]
            for group in self.smoke.groups
            for case_id in dict.fromkeys((*group.cases, group.debug, group.preview))
        )

    def expand(self, profile: Profile = "full") -> tuple[Expansion, ...]:
        """Expand in declaration order (group order for smoke), then case and layout order."""
        return tuple(
            Expansion(scenario.primary_skill, scenario.name, case.id, layout)
            for scenario, case in self.selected_cases(profile)
            for layout in scenario.layout
        )

    def manifest(self, profile: Profile = "full") -> dict[str, object]:
        """Return a detached, JSON-compatible audit manifest with quotas and case settings."""
        selected = self.selected_cases(profile)
        selected_refs = {f"{scenario.name}.{case.id}" for scenario, case in selected}
        contrasts = [
            (index, contrast)
            for index, contrast in enumerate(self.contrasts)
            if set(contrast.members) <= selected_refs
        ]
        contrast_indices = {
            member: index for index, contrast in contrasts for member in contrast.members
        }
        entries = []
        for scenario, case in selected:
            for layout in scenario.layout:
                entry = Expansion(scenario.primary_skill, scenario.name, case.id, layout)
                item = _record(entry)
                item.update(
                    evaluator=scenario.evaluator,
                    player_distance_tiles=_plain(scenario.player_distance_tiles),
                    reject=scenario.reject,
                    contrast_index=contrast_indices.get(f"{scenario.name}.{case.id}"),
                    **_record(case, omit={"id"}),
                )
                entries.append(item)
        return {
            "schema_version": self.schema_version,
            "recipe_id": self.recipe_id,
            "digest": self.digest,
            "scope": _record(self.scope),
            "defaults": _record(self.defaults),
            "families": _plain(self.families),
            "profile": profile,
            "parameters": _record(self.smoke if profile == "smoke" else self.full),
            "contrasts": [dict(index=index, **_record(contrast)) for index, contrast in contrasts],
            "entries": entries,
        }

    def manifest_json(self, profile: Profile = "full") -> str:
        """Serialize the audit manifest deterministically without assigning runtime sources."""
        return (
            json.dumps(self.manifest(profile), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        )


class BindingRegistry(Protocol):
    """Resolve runnable bindings for the exact branch/layout selected by a profile.

    Notes:
        Return None for unsupported combinations. Resolution is offline and must not invoke
        a binding. Teacher and evaluator implementations must be independent candidates.

    Attributes:
        resolve_constructor (Callable): Resolve a construction branch and layout.
        resolve_teacher (Callable): Resolve an applicable teacher candidate.
        resolve_evaluator (Callable): Resolve an applicable independent evaluator.
    """

    def resolve_constructor(self, scenario: str, case: str, layout: str) -> Callable | None: ...

    def resolve_teacher(
        self, name: str, scenario: str, case: str, layout: str
    ) -> Callable | None: ...

    def resolve_evaluator(
        self, name: str, scenario: str, case: str, layout: str
    ) -> Callable | None: ...


_Bindings = dict[tuple[str, str, str], tuple[Callable, Callable, tuple[Callable, ...]]]


def validate_bindings(
    recipe: Recipe, registry: BindingRegistry, *, profile: Profile = "full"
) -> _Bindings:
    """Resolve once per address; reject missing or aliased bindings without running them."""
    errors = []
    resolved = {}
    for scenario, case in recipe.selected_cases(profile):
        for layout in scenario.layout:
            coordinates = (scenario.name, case.id, layout)
            where = ".".join(coordinates)
            constructor = registry.resolve_constructor(*coordinates)
            evaluator = registry.resolve_evaluator(scenario.evaluator, *coordinates)
            teachers = tuple(registry.resolve_teacher(name, *coordinates) for name in case.teachers)
            if not callable(constructor):
                errors.append(f"{where}: missing constructor")
            if not callable(evaluator):
                errors.append(f"{where}: missing evaluator {scenario.evaluator!r}")
            for name, teacher in zip(case.teachers, teachers, strict=True):
                if not callable(teacher):
                    errors.append(f"{where}: missing teacher candidate {name!r}")
                elif _same_binding(teacher, evaluator):
                    errors.append(f"{where}: teacher {name!r} aliases its evaluator")
            if teachers[0] is not None and _same_binding(*teachers):
                errors.append(f"{where}: teacher candidates alias one binding")
            resolved[coordinates] = constructor, evaluator, teachers
    if errors:
        raise RecipeError("unresolved recipe bindings:\n" + "\n".join(errors))
    # All non-callables above are accumulated for one error report before returning.
    return cast(_Bindings, resolved)


def _same_binding(first, second) -> bool:
    return first is second or (
        ismethod(first)
        and ismethod(second)
        and first.__self__ is second.__self__
        and first.__func__ is second.__func__
    )


def _plain(value):
    if is_dataclass(value):
        return _record(value)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _record(value, *, omit=frozenset()) -> dict[str, object]:
    return {
        field.name: _plain(getattr(value, field.name))
        for field in fields(value)
        if field.name not in omit
    }


def _fail(path: str, message: str) -> NoReturn:
    raise RecipeError(f"{path}: {message}")


def _table(
    value: object,
    path: str,
    *,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> dict[str, object]:
    if type(value) is not dict:
        _fail(path, "expected a table")
    # The recipe decoder and the public manifest both use string keys.
    table = cast(dict[str, object], value)
    missing = set(required) - table.keys()
    unknown = table.keys() - set(required) - set(optional)
    if missing or unknown:
        _fail(path, f"missing fields {sorted(missing)!r}; unknown fields {sorted(unknown)!r}")
    return table


def _check_exact(value: object, expected: _T, path: str) -> _T:
    if type(value) is not type(expected) or value != expected:
        _fail(path, f"expected {expected!r}, got {value!r}")
    return expected


def _text(value, path: str) -> str:
    if type(value) is not str or not value or value != value.strip() or not value.isprintable():
        _fail(path, "expected non-blank printable text without surrounding whitespace")
    return value


def _identifier(value, path: str) -> str:
    if type(value) is not str or not _IDENTIFIER.fullmatch(value):
        _fail(path, "expected a lowercase identifier")
    return value


def _enum(value, path: str, allowed: frozenset[str]) -> str:
    if type(value) is not str or value not in allowed:
        _fail(path, f"expected one of {sorted(allowed)!r}, got {value!r}")
    return value


def _int(value, path: str, *, low: int = 1, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        bounds = f"{low}..{high}" if high is not None else f">= {low}"
        _fail(path, f"expected an integer {bounds}, got {value!r}")
    return value


def _float(value, path: str, *, low: float, high: float) -> float:
    if type(value) is not float or not low <= value <= high:
        _fail(path, f"expected a finite float {low}..{high}, got {value!r}")
    return value


def _array(value, path: str, *, count: int | None = None, minimum: int = 1) -> list:
    if type(value) is not list:
        _fail(path, "expected an array")
    if count is not None:
        if len(value) != count:
            _fail(path, f"expected exactly {count} items, got {len(value)}")
    elif len(value) < minimum:
        _fail(path, f"expected at least {minimum} items")
    return value


def _unique(values: tuple[_H, ...], path: str) -> tuple[_H, ...]:
    if len(values) != len(set(values)):
        _fail(path, "duplicate items")
    return values


def _identifiers(value: object, path: str, *, count: int) -> tuple[str, ...]:
    return _unique(
        tuple(
            _identifier(item, f"{path}[{i}]")
            for i, item in enumerate(_array(value, path, count=count))
        ),
        path,
    )


def _actions(value, path: str) -> tuple[str, ...]:
    return _unique(
        tuple(
            _enum(item, f"{path}[{i}]", _ACTION_GROUPS)
            for i, item in enumerate(_array(value, path))
        ),
        path,
    )


def _limits(
    table: Mapping[str, object],
    path: str,
    parent: Defaults | Scenario | None = None,
) -> dict:
    values = {}
    validators = {
        "source": lambda value, field: _enum(value, field, frozenset({"controlled", "natural"})),
        "max_attempts": lambda value, field: _int(value, field, high=3),
        "max_steps": lambda value, field: _int(value, field, high=192),
    }
    for key, check in validators.items():
        if key in table:
            values[key] = check(table[key], f"{path}.{key}")
        else:
            values[key] = getattr(parent, key)
    return values


def _parse_scope(value) -> Scope:
    expected = Scope("Repentance", "1.7.9b.J835", 1, 0, "hard", True)
    constants = _record(expected)
    table = _table(value, "scope", required=tuple(constants))
    for key, val in constants.items():
        _check_exact(table[key], val, f"scope.{key}")
    return expected


def _parse_defaults(value) -> Defaults:
    fixed = {
        "loss_scope": "valid_steps",
        "case_distribution": "uniform",
        "layout_distribution": "uniform",
        "split_unit": "source_group",
    }
    table = _table(
        value,
        "defaults",
        required=("source", "max_attempts", "max_steps", *fixed, "split_percent"),
    )
    split_path = "defaults.split_percent"
    split = _table(table["split_percent"], split_path, required=("train", "validation", "test"))
    percentages = {key: _int(val, f"{split_path}.{key}", high=100) for key, val in split.items()}
    if sum(percentages.values()) != 100:
        _fail(split_path, "source split percentages must sum to 100")
    for key, val in fixed.items():
        _check_exact(table[key], val, f"defaults.{key}")
    return Defaults(
        **_limits(table, "defaults"),
        **fixed,
        split_percent=MappingProxyType(percentages),
    )


def _parse_families(value) -> Mapping[str, tuple[int, ...]]:
    table = _table(value, "families", required=tuple(_FAMILIES))
    families = {}
    for name, expected in _FAMILIES.items():
        path = f"families.{name}"
        members = _array(table[name], path)
        if any(type(item) is not int for item in members) or sorted(members) != list(expected):
            _fail(path, f"expected each primary skill {expected!r} once")
        families[name] = tuple(members)
    return MappingProxyType(families)


def parse_goal(value, path: str, ref: str) -> Mapping[str, object]:
    """Validate the shared goal vocabulary and the additional constraints of a recipe case."""
    try:
        parts = goal_parts(value, path)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    if (parts is None) != (ref in _EMPTY_GOALS):
        _fail(path, f"unexpected empty-goal assignment for {ref}")
    if parts is not None:
        direction = ref.split(".")[1] if ref.startswith("choose_door.") else None
        if parts[2] != direction:
            _fail(f"{path}.direction", f"expected {direction!r}")
    return MappingProxyType(value)


def _check_goal_actions(goal: Mapping[str, object], actions: tuple[str, ...], path: str) -> None:
    if "empty" in goal:
        if set(actions) != {"move"}:
            _fail(path, "an empty goal permits only movement (and implicit release)")
        return
    verb, obj = goal["verb"], goal["object"]
    required = set(_REQUIRED_ACTIONS.get(verb, "move").split())
    if verb == "use_once":
        required = {"Space" if obj == "active_slot" else "Q"}
    allowed = required | {"move"} | set(_OPTIONAL_ACTIONS.get(verb, "").split())
    if not required <= set(actions) <= allowed:
        _fail(path, f"action groups conflict with public goal {verb!r}/{obj!r}")


def _parse_case(value, path: str, scenario: Scenario) -> Case:
    table = _table(
        value,
        path,
        required=("id", "public_goal", "setup", "evidence"),
        optional=("actions", "teachers", "source", "max_attempts", "max_steps", "loss_scope"),
    )
    case_id = _identifier(table["id"], f"{path}.id")
    ref = f"{scenario.name}.{case_id}"
    goal = parse_goal(table["public_goal"], f"{path}.public_goal", ref)
    actions = scenario.actions
    if "actions" in table:
        actions = _actions(table["actions"], f"{path}.actions")
        if not set(actions) <= set(scenario.actions):
            _fail(f"{path}.actions", "case cannot add action groups to the scenario")
    _check_goal_actions(goal, actions, f"{path}.actions")
    teachers = scenario.teachers
    if "teachers" in table:
        teachers = _identifiers(table["teachers"], f"{path}.teachers", count=2)
        if scenario.evaluator in teachers:
            _fail(f"{path}.teachers", "the evaluator cannot also be a teacher candidate")
    if "loss_scope" in table:
        _check_exact(table["loss_scope"], scenario.loss_scope, f"{path}.loss_scope")
    return Case(
        id=case_id,
        public_goal=goal,
        actions=actions,
        teachers=teachers,
        setup=_text(table["setup"], f"{path}.setup"),
        evidence=_text(table["evidence"], f"{path}.evidence"),
        loss_scope=scenario.loss_scope,
        **_limits(table, path, scenario),
    )


def _parse_scenario(value, path: str, defaults: Defaults) -> Scenario:
    table = _table(
        value,
        path,
        required=(
            "primary_skill",
            "name",
            "title",
            "layout",
            "teachers",
            "evaluator",
            "actions",
            "cases",
            "related_skills",
            "reject",
        ),
        optional=("source", "max_attempts", "max_steps", "loss_scope", "player_distance_tiles"),
    )
    skill = _int(table["primary_skill"], f"{path}.primary_skill", high=_SKILL_COUNT)
    expected_name, expected_cases, layout_count = _COVERAGE[skill - 1]
    name = _check_exact(table["name"], expected_name, f"{path}.name")
    path = f"scenario.{name}"
    related = _unique(
        tuple(
            _int(item, f"{path}.related_skills", high=_SKILL_COUNT)
            for item in _array(table["related_skills"], f"{path}.related_skills", minimum=0)
        ),
        f"{path}.related_skills",
    )
    if skill in related:
        _fail(f"{path}.related_skills", "must not include the primary skill")
    distance = None
    if "player_distance_tiles" in table:
        distance_path = f"{path}.player_distance_tiles"
        bounds = _array(table["player_distance_tiles"], distance_path, count=2)
        low, high = (_int(item, distance_path) for item in bounds)
        if low > high:
            _fail(distance_path, "lower distance exceeds upper distance")
        distance = (low, high)
    teachers = _identifiers(table["teachers"], f"{path}.teachers", count=2)
    evaluator = _identifier(table["evaluator"], f"{path}.evaluator")
    if evaluator in teachers:
        _fail(f"{path}.teachers", "the evaluator cannot also be a teacher candidate")
    expected_loss = "after_visible_no_effect" if skill == 23 else "valid_steps"
    loss_scope = _check_exact(
        table.get("loss_scope", defaults.loss_scope), expected_loss, f"{path}.loss_scope"
    )
    scenario = Scenario(
        primary_skill=skill,
        name=name,
        title=_text(table["title"], f"{path}.title"),
        layout=_identifiers(table["layout"], f"{path}.layout", count=layout_count),
        teachers=teachers,
        evaluator=evaluator,
        actions=_actions(table["actions"], f"{path}.actions"),
        cases=(),
        related_skills=related,
        player_distance_tiles=distance,
        reject=_text(table["reject"], f"{path}.reject"),
        loss_scope=loss_scope,
        **_limits(table, path, defaults),
    )
    case_path = f"{path}.cases"
    expected_case_ids = set(expected_cases.split())
    cases = tuple(
        _parse_case(raw, f"{case_path}[{i}]", scenario)
        for i, raw in enumerate(_array(table["cases"], case_path, count=len(expected_case_ids)))
    )
    actual_case_ids = set(_unique(tuple(case.id for case in cases), case_path))
    if actual_case_ids != expected_case_ids:
        _fail(
            case_path,
            f"missing branches {sorted(expected_case_ids - actual_case_ids)!r}; "
            f"unknown branches {sorted(actual_case_ids - expected_case_ids)!r}",
        )
    if set(scenario.actions) != set().union(*(case.actions for case in cases)):
        _fail(f"{path}.actions", "scenario action groups must be authorized by at least one case")
    return replace(scenario, cases=cases)


def _index_scenarios(scenarios: tuple[Scenario, ...]) -> dict[str, tuple[Scenario, Case]]:
    _unique(tuple(scenario.primary_skill for scenario in scenarios), "scenario.primary_skill")
    _unique(tuple(scenario.title for scenario in scenarios), "scenario.title")
    branches = {}
    permissions = {}
    for scenario in scenarios:
        envelope = frozenset(scenario.actions)
        for case in scenario.cases:
            ref = f"{scenario.name}.{case.id}"
            branches[ref] = (scenario, case)
            key = (envelope, tuple(sorted(case.public_goal.items())))
            actions = frozenset(case.actions)
            if permissions.setdefault(key, actions) != actions:
                _fail(
                    f"{ref}.actions",
                    "identical public goal and scenario authorization have different permissions",
                )
    return branches


def _parse_contrasts(value, branches: Mapping[str, tuple[Scenario, Case]]) -> tuple[Contrast, ...]:
    contrasts = []
    seen_members = set()
    # No branch can belong to two groups, so an exact count of distinct
    # registered comparisons covers every goal and condition factor.
    total = len(_GOAL_CONTRASTS) + len(_CONDITION_CONTRASTS)
    for i, raw in enumerate(_array(value, "contrast", count=total)):
        path = f"contrast[{i}]"
        table = _table(raw, path, required=("vary", "members"), optional=("factor",))
        vary = _enum(table["vary"], f"{path}.vary", frozenset({"goal", "condition"}))
        ref_path = f"{path}.members"
        refs = _unique(
            tuple(_text(item, ref_path) for item in _array(table["members"], ref_path, minimum=2)),
            ref_path,
        )
        for ref in refs:
            if ref not in branches:
                _fail(ref_path, f"unknown scenario.case reference {ref!r}")
            if ref in seen_members:
                _fail(ref_path, f"branch {ref!r} belongs to more than one comparison")
        seen_members.update(refs)
        members = [branches[ref] for ref in refs]
        if (
            len(
                {
                    (frozenset(scenario.layout), scenario.player_distance_tiles)
                    for scenario, _ in members
                }
            )
            != 1
        ):
            _fail(ref_path, "comparison branches must have matching layouts and distance bounds")
        if len({case.source for _, case in members}) != 1:
            _fail(ref_path, "comparison branches must use the same source type")
        if len({(case.max_steps, case.max_attempts, case.loss_scope) for _, case in members}) != 1:
            _fail(ref_path, "comparison branches must use the same budgets and loss scope")
        goals = {tuple(sorted(case.public_goal.items())) for _, case in members}
        factor = None
        if vary == "goal":
            if "factor" in table or len(goals) != len(refs):
                _fail(path, "a goal contrast requires distinct public goals and no factor")
            if frozenset(refs) not in _GOAL_CONTRASTS:
                _fail(ref_path, "branches conflict with the v1 goal comparisons")
        else:
            factor = _enum(table.get("factor"), f"{path}.factor", frozenset(_CONDITION_CONTRASTS))
            if set(refs) != set(_CONDITION_CONTRASTS[factor].split()):
                _fail(path, "condition factor conflicts with its v1 branch references")
            if len(goals) != 1 or len({frozenset(case.actions) for _, case in members}) != 1:
                _fail(path, "a condition contrast must keep the public goal and permissions fixed")
            if len({frozenset(case.teachers) for _, case in members}) != 1:
                _fail(path, "a condition contrast must keep the teacher candidate pool fixed")
            if len({case.setup for _, case in members}) != len(refs):
                _fail(path, "a condition contrast requires distinct setup descriptions")
        contrasts.append(Contrast(vary, refs, factor))
    return tuple(contrasts)


_SMOKE_LIMITS = {
    "max_segments": 128,
    "max_interaction_steps": 12288,
    "max_optimizer_updates": 64,
    "max_wall_seconds": 1800,
    "max_steps_per_segment": 96,
    "teacher_pairs_per_group": 8,
    "train_segments_per_group": 6,
    "debug_segments_per_group": 1,
    "preview_segments_per_group": 1,
    "policy_pairs_per_group": 4,
}
_SMOKE_GROUPS = {
    "pickup": (("coin", "key"), "solo_coin", "key"),
    "chest": (("ordinary_key", "no_access", "golden_key_only"), "no_access", "ordinary_key"),
    "switch_drop": (("switch_active", "drop_card"), "drop_card", "switch_active"),
    "move_shoot": (("strafe", "retreat"), "strafe", "retreat"),
}
_SMOKE_QUOTAS = {
    2: {"teacher_pairs": (4, 4), "train": (3, 3), "policy_pairs": (2, 2)},
    3: {"teacher_pairs": (3, 3, 2), "train": (2, 2, 2), "policy_pairs": (1, 1, 2)},
}


def _parse_smoke(value, branches: Mapping[str, tuple[Scenario, Case]]) -> SmokeProfile:
    path = "profiles.smoke"
    table = _table(value, path, required=(*_SMOKE_LIMITS, "policy_snapshots", "groups"))
    for key, expected in _SMOKE_LIMITS.items():
        _check_exact(table[key], expected, f"{path}.{key}")
    snapshots = ("initial", "short_train")
    _check_exact(table["policy_snapshots"], list(snapshots), f"{path}.policy_snapshots")
    groups = tuple(
        _parse_smoke_group(raw, f"{path}.groups[{i}]", branches)
        for i, raw in enumerate(_array(table["groups"], f"{path}.groups", count=len(_SMOKE_GROUPS)))
    )
    _unique(tuple(group.scenario for group in groups), f"{path}.groups scenarios")
    _unique(tuple(group.name for group in groups), f"{path}.groups names")
    # The v1 group quotas and segment cap are fixed. The live schedule audits
    # actual dispatch totals independently of these recipe constants.
    return SmokeProfile(**_SMOKE_LIMITS, policy_snapshots=snapshots, groups=groups)


def _parse_smoke_group(
    value, path: str, branches: Mapping[str, tuple[Scenario, Case]]
) -> SmokeGroup:
    table = _table(
        value,
        path,
        required=(
            "name",
            "scenario",
            "cases",
            "teacher_pairs",
            "train",
            "policy_pairs",
            "debug",
            "preview",
        ),
    )
    name = _text(table["name"], f"{path}.name")
    scenario = _enum(table["scenario"], f"{path}.scenario", frozenset(_SMOKE_GROUPS))
    cases, debug, preview = _SMOKE_GROUPS[scenario]
    _check_exact(table["cases"], list(cases), f"{path}.cases")
    _check_exact(table["debug"], debug, f"{path}.debug")
    _check_exact(table["preview"], preview, f"{path}.preview")
    quotas = _SMOKE_QUOTAS[len(cases)]
    for purpose, expected in quotas.items():
        quota_path = f"{path}.{purpose}"
        for i, item in enumerate(_array(table[purpose], quota_path, count=len(expected))):
            _check_exact(item, expected[i], f"{quota_path}[{i}]")
    for case_id in dict.fromkeys((*cases, debug, preview)):
        ref = f"{scenario}.{case_id}"
        case = branches[ref][1]
        if case.max_steps > _SMOKE_LIMITS["max_steps_per_segment"]:
            _fail(path, f"{ref}.max_steps exceeds the smoke segment step cap")
    return SmokeGroup(name, scenario, cases, **quotas, debug=debug, preview=preview)


def _parse_full(value, scenarios: tuple[Scenario, ...]) -> FullProfile:
    path = "profiles.full"
    table = _table(value, path, required=tuple(field.name for field in fields(FullProfile)))
    include = _check_exact(table["include"], "all", f"{path}.include")
    unit = _check_exact(table["unit"], "committed_loss_step", f"{path}.unit")
    skill_share = _float(
        table["skill_uniform_fraction"], f"{path}.skill_uniform_fraction", low=0, high=1
    )
    family_share = _float(
        table["family_uniform_fraction"], f"{path}.family_uniform_fraction", low=0, high=1
    )
    if not math.isclose(skill_share + family_share, 1.0, rel_tol=0.0, abs_tol=1e-12):
        _fail(path, "uniform sampling fractions must sum to one")
    largest_coverage = max(len(scenario.layout) * len(scenario.cases) for scenario in scenarios)
    return FullProfile(
        include=include,
        unit=unit,
        skill_uniform_fraction=skill_share,
        family_uniform_fraction=family_share,
        initial_coverage_segments_per_skill=_int(
            table["initial_coverage_segments_per_skill"],
            f"{path}.initial_coverage_segments_per_skill",
            low=largest_coverage,
        ),
        max_target_uses_per_round=_int(
            table["max_target_uses_per_round"], f"{path}.max_target_uses_per_round", high=4
        ),
        adaptive_fraction=_float(
            table["adaptive_fraction"], f"{path}.adaptive_fraction", low=0, high=0.2
        ),
        max_share_multiplier=_float(
            table["max_share_multiplier"], f"{path}.max_share_multiplier", low=1, high=1.5
        ),
        consecutive_validation_rounds=_int(
            table["consecutive_validation_rounds"], f"{path}.consecutive_validation_rounds", low=2
        ),
    )


def load_recipe(path: Path, *, game_dir: Path | None = None) -> Recipe:
    """Read the exact TOML bytes once, validate the whole v1 recipe and freeze its records."""
    with open_regular(resolve_nonprivate_path(path, game_dir=game_dir)) as (stream, _):
        content = stream.read()
    try:
        raw = tomllib.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise RecipeError(f"{path}: invalid recipe TOML: {exc}") from exc
    version = _check_exact(raw.get("schema_version"), _SCHEMA_VERSION, "schema_version")
    root = _table(
        raw,
        "recipe",
        required=(
            "schema_version",
            "recipe_id",
            "scope",
            "defaults",
            "families",
            "scenario",
            "contrast",
            "profiles",
        ),
    )
    recipe_id = _check_exact(root["recipe_id"], _RECIPE_ID, "recipe_id")
    scope = _parse_scope(root["scope"])
    defaults = _parse_defaults(root["defaults"])
    families = _parse_families(root["families"])
    scenarios = tuple(
        _parse_scenario(value, f"scenario[{i}]", defaults)
        for i, value in enumerate(_array(root["scenario"], "scenario", count=_SKILL_COUNT))
    )
    branches = _index_scenarios(scenarios)
    contrasts = _parse_contrasts(root["contrast"], branches)
    profiles = _table(root["profiles"], "profiles", required=("smoke", "full"))
    return Recipe(
        schema_version=version,
        recipe_id=recipe_id,
        digest=hashlib.sha256(content).hexdigest(),
        scope=scope,
        defaults=defaults,
        families=families,
        scenarios=scenarios,
        contrasts=contrasts,
        smoke=_parse_smoke(profiles["smoke"], branches),
        full=_parse_full(profiles["full"], scenarios),
    )

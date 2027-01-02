"""Freeze disjoint, repeatable sources for the four live J835 exercises."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

from isaacvision.config.paths import checked_path, open_regular, resolve_nonprivate_path
from isaacvision.gym.bridge.scene import Placement

from ..config import Settings
from .permissions import permissions, public_actions
from .recipe import Case, Recipe, RecipeError, Scenario, SmokeGroup

_FAMILIES = {
    "pickup": "pickup",
    "chest": "chest",
    "switch_drop": "ctrl",
    "move_shoot": "combat",
}
LIVE_EVALUATORS = {
    "pickup": "pickup_v1",
    "chest": "chest_v1",
    "switch_drop": "switch_drop_v1",
    "move_shoot": "moving_hit_v1",
}
_DEVELOPMENT = ("selection", "confirmation", "rules")
MAX_SOURCE_BYTES = 2 << 20
SMOKE = ("screen", "train", "debug", "preview", "policy")
MOVING_SETUP = (4, 4, 4, 4, 0)
_Geometry = tuple[str, bool, bool, bool, int, int, int]
# J835 calibration fixtures are held out by seed AND by near-duplicate grid.
# Keep only construction coordinates here, never observations or outcomes.
_DIAGNOSTICS = (
    (705, ("chest", True, False, False, 320, 280, 4)),
    (705, ("pickup", True, False, False, 360, 240, 3)),
    (12345, ("chest", False, False, False, 320, 280, 3)),
    (12345, ("ctrl", False, False, False, 320, 280, 0)),
    (12345, ("pickup", True, False, False, 320, 280, 4)),
    (44987, ("ctrl", False, False, False, 280, 240, 0)),
    (139962, ("combat", False, False, False, 360, 320, 4)),
    (139962, ("combat", False, False, True, 360, 320, 4)),
    (235702, ("pickup", True, False, False, 320, 240, 5)),
    (337782, ("chest", False, False, False, 360, 240, 3)),
    (903803, ("chest", True, False, False, 280, 320, 4)),
    (973071, ("combat", False, False, False, 280, 240, 3)),
    (973071, ("combat", False, False, True, 280, 240, 3)),
    (20171231, ("ctrl", False, True, False, 320, 240, 0)),
    (20171231, ("pickup", False, False, False, 280, 320, 4)),
    (20171231, ("pickup", False, False, False, 320, 280, 4)),
)
_HELD_SEEDS = frozenset(seed for seed, _ in _DIAGNOSTICS)
_HELD_GRIDS = frozenset(grid for _, grid in _DIAGNOSTICS)


def _rng(root: int, *parts: str | int) -> Random:
    token = "/".join(map(str, (root, *parts)))
    return Random(sha256(token.encode("ascii")).digest())


def _step(n: int, a: int, b: int, c: int) -> int:
    n ^= n >> a
    n ^= (n << b) & 0xFFFFFFFF
    return n ^ (n >> c)


def initial_display(seed: int, *, cellar: bool) -> bool:
    """Conservatively require one of the two calibrated first-room displays.

    Only the initial backdrop and HUD visibility are tested. In native J835
    the first floor uses slot 1 (0093e220, 00705f30), with the alternate
    backdrops assigned by 00713a20. Exclude potential Darkness or Unknown
    overlays (00711e60) even when the initial curse roll could skip them.
    The actual game image must still pass independently. Never use this
    predicate for events, loot or anything beyond the opening draw.
    """
    stage = _step(_step(seed, 3, 23, 25), 3, 23, 25)
    if (stage % 2 == 0) != cellar or stage % 3 == 0:
        return False
    for _ in range(4):
        stage = _step(stage, 5, 9, 7)
    return stage % 6 not in (2, 3)


@dataclass(frozen=True, slots=True)
class Trial:
    """Identify one frozen exercise, including the private preparation fields.

    Notes:
        Both competitors use the same trial. A source can contain multiple
        trials differing in goal or access, always in a single partition.
        Never pass this object to the candidate or policy.

    Attributes:
        partition (str): Development use or one of the five smoke purposes.
        source (str): Parent source shared by all contrasts.
        seed (int): Private nonzero uint32 start seed.
        scenario (str): Recipe scenario identifier.
        case (str): Recipe branch within the scenario.
        layout (str): Effective layout ID.
        placement (Placement): Restricted native preparation.
        recipe (str): SHA-256 of the immutable recipe bytes.
    """

    partition: str
    source: str
    seed: int
    scenario: str
    case: str
    layout: str
    placement: Placement
    recipe: str

    @property
    def key(self) -> str:
        return f"{self.partition}.{self.source}.{self.case}"

    @property
    def setup(self) -> tuple[int, ...]:
        return MOVING_SETUP if self.layout == "moving_start" else ()

    @property
    def geometry(self) -> _Geometry:
        """Group task variants on the same grid, including mirrored objects."""
        p = self.placement
        return (
            p.family,
            self.layout.endswith("detour"),
            bool(self.setup),
            p.condition == "threat",
            p.x,
            p.y,
            p.distance,
        )

    def binding(self, recipe: Recipe) -> tuple[Scenario, Case]:
        """Look up a scheduled task in the recipe that produced its plan."""
        scenario = next(s for s in recipe.scenarios if s.name == self.scenario)
        return scenario, next(b for b in scenario.cases if b.id == self.case)

    def manifest(self) -> dict:
        """Keep the authorization out of the record: loading a record cannot authorize it."""
        return asdict(self)


def _placement(name: str, case: str, layout: str, **params: int) -> Placement:
    family = _FAMILIES[name]
    if name == "pickup":
        condition = "solo_coin" if case == "solo_coin" else layout
    elif name == "chest":
        condition = case + ("_detour" if layout == "detour" else "")
    elif name == "switch_drop":
        condition = "backpack"
    else:
        condition = "threat" if layout.endswith("visible_threat") else "clear_path"
    return Placement(family=family, condition=condition, **params)


def _cells(name: str, layout: str) -> list[tuple[int, int, int]]:
    # Use a full tile to separate distinct player positions. A single obstacle
    # sits two tiles out, so leave at least two more tiles to a detour target.
    if name == "switch_drop":
        return list(product(range(240, 401, 40), range(200, 321, 40), (0,)))
    ys = (240, 320) if layout.endswith("visible_threat") else (240, 280, 320)
    distances = (4, 5) if layout == "detour" else (3, 4, 5)
    return [
        (x, y, d)
        for x, y, d in product(range(240, 401, 40), ys, distances)
        if abs(x - 320) + 40 * d <= 200
    ]


def _patterns(group: SmokeGroup, purpose: str) -> Iterator[tuple[str, int, tuple[str, ...]]]:
    """Allocate physical groups first. Branch and competitor order come later."""
    name = group.scenario
    layouts = {
        "pickup": ("clear_path", "detour", "clear_path", "detour"),
        "chest": ("clear_path", "detour", "clear_path", "detour"),
        "switch_drop": ("stationary_start", "moving_start") * 2,
        "move_shoot": ("left_clear", "right_visible_threat", "right_clear", "left_visible_threat"),
    }[name]
    if purpose in ("debug", "preview"):
        branch = group.debug if purpose == "debug" else group.preview
        index = 0 if purpose == "debug" else 1
        yield layouts[index], index, (branch,)
        return
    if purpose == "rules":
        # Two independent script controls: a positive and an inactive attempt.
        for index in range(2):
            yield layouts[0], index, (group.cases[0],)
        return
    if purpose in ("selection", "confirmation"):
        quotas = (4,) * len(group.cases)
    else:
        quotas = getattr(
            group, {"screen": "teacher_pairs", "policy": "policy_pairs", "train": "train"}[purpose]
        )
    for index in range(max(quotas)):
        cases = tuple(
            case for case, count in zip(group.cases, quotas, strict=True) if index < count
        )
        yield layouts[index], index, cases


def _side(name: str, layout: str, index: int, phase: int) -> int:
    if name == "switch_drop":
        return 0
    if name == "move_shoot":
        return -1 if layout.startswith("left_") else 1
    return (-1, 1, 1, -1)[index] * phase


def _branch_counts(group: SmokeGroup, purpose: str) -> Counter[str]:
    """Read the case totals independently of the physical layout allocator."""
    if purpose in ("selection", "confirmation"):
        return Counter(dict.fromkeys(group.cases, 4))
    if purpose == "rules":
        return Counter({group.cases[0]: 2})
    if purpose in ("preview", "debug"):
        return Counter([getattr(group, purpose)])
    counts = {"screen": group.teacher_pairs, "policy": group.policy_pairs, "train": group.train}
    return Counter(dict(zip(group.cases, counts[purpose], strict=True)))


def schedule(recipe: Recipe, settings: Settings, *, reserved=()) -> dict[str, tuple[Trial, ...]]:
    """Return the versioned live source manifest, without creating any processes.

    ``reserved`` contains additional diagnostic ``(seed, geometry)`` pairs.
    Reject a depleted stratum before a task starts. Changing the source plan
    after a failure is not a permitted retry.
    """
    reserved = tuple(reserved)
    seeds = set(_HELD_SEEDS).union(seed for seed, _ in reserved)
    occupied = set(_HELD_GRIDS).union(tuple(geom) for _, geom in reserved)
    result = {}
    for purpose in (*_DEVELOPMENT, *SMOKE):
        tasks = []
        for group in recipe.smoke.groups:
            name = group.scenario
            phase = _rng(settings.seed, purpose, name, "mirror").choice((-1, 1))
            rows = []
            for layout, index, members in _patterns(group, purpose):
                stream = _rng(settings.seed, purpose, name, index, "start")
                cellar = name == "chest" or layout == "detour"
                for _ in range(512):
                    seed = stream.randrange(1, 2**32)
                    if seed not in seeds and initial_display(seed, cellar=cellar):
                        break
                else:
                    raise RecipeError("opening display stratum exhausted")
                seeds.add(seed)
                # Opaque, purpose-bound grouping ID. No native seeds in public views.
                source = sha256(
                    f"{recipe.digest}/{purpose}/{name}/{index}/{seed}".encode()
                ).hexdigest()[:20]
                side = _side(name, layout, index, phase)
                positions = _cells(name, layout)
                _rng(settings.seed, source, "position").shuffle(positions)
                for x, y, distance in positions:
                    group_rows = []
                    for case in members:
                        p = _placement(
                            name,
                            case,
                            layout,
                            x=x,
                            y=y,
                            side=side,
                            distance=distance,
                            settle_ticks=settings.settle_ticks,
                        )
                        row = Trial(purpose, source, seed, name, case, layout, p, recipe.digest)
                        group_rows.append(row)
                    if group_rows[0].geometry not in occupied:
                        occupied.add(group_rows[0].geometry)
                        break
                else:
                    raise RecipeError(f"no independent {name}/{layout} layout remaining")
                if index % 2:
                    group_rows.reverse()
                rows.append(group_rows)
            # Interleave sources instead of repeating a visible scene back to back.
            for offset in range(max(map(len, rows))):
                tasks.extend(row[offset] for row in rows if offset < len(row))
        result[purpose] = tuple(tasks)
    validate_schedule(recipe, result)
    return result


def first_pairs(recipe: Recipe, plan: dict[str, tuple[Trial, ...]]) -> tuple[Trial, ...]:
    """Select the first two fixed starts per live family before any competition."""
    return tuple(
        trial
        for group in recipe.smoke.groups
        for trial in [t for t in plan["selection"] if t.scenario == group.scenario][:2]
    )


def validate_schedule(recipe: Recipe, plan: dict[str, tuple[Trial, ...]]) -> None:
    """Cross-check source ownership, registration and the whole interaction budget."""
    if set(plan) != set((*_DEVELOPMENT, *SMOKE)):
        raise RecipeError("incomplete source plan")
    # A recipe can also be used offline. Check the live-only constraints once
    # per branch, before the same task is dispatched or replayed many times.
    live = {}
    for scene, case in recipe.selected_cases("smoke"):
        if case.source != "controlled" or case.max_steps != recipe.smoke.max_steps_per_segment:
            raise RecipeError("invalid live branch or segment budget")
        if scene.evaluator != LIVE_EVALUATORS[scene.name]:
            raise RecipeError(f"unregistered live evaluator for {scene.name}")
        authorized = permissions(case.actions)
        if "moving_start" in scene.layout and not set(MOVING_SETUP).issubset(authorized):
            raise RecipeError(f"unauthorized moving preparation for {scene.name}.{case.id}")
        try:
            expected = public_actions(case.public_goal)
        except KeyError as exc:
            raise RecipeError(f"unsupported live public goal for {scene.name}.{case.id}") from exc
        if authorized != expected:
            raise RecipeError(f"permissions disagree with public goal for {scene.name}.{case.id}")
        live[scene.name, case.id] = scene.layout
    seeds, owners, layouts, tasks = {}, {}, {}, set()
    segments = 0
    for purpose, trials in plan.items():
        for row in trials:
            if row.recipe != recipe.digest or row.layout not in live.get(
                (row.scenario, row.case), ()
            ):
                raise RecipeError("invalid live branch or recipe")
            if row.seed in _HELD_SEEDS or row.geometry in _HELD_GRIDS:
                raise RecipeError("diagnostic seed or near-duplicate layout in live sources")
            if row.partition != purpose or row.key in tasks:
                raise RecipeError("foreign or repeated trial")
            if row.scenario == "move_shoot" and row.placement.side != (
                -1 if row.layout.startswith("left_") else 1
            ):
                raise RecipeError("combat side disagrees with layout")
            tasks.add(row.key)
            provenance = (purpose, row.seed, row.geometry, row.placement.side, row.layout)
            if (
                owners.setdefault(row.source, provenance) != provenance
                or seeds.setdefault(row.seed, row.source) != row.source
                or layouts.setdefault(row.geometry, row.source) != row.source
            ):
                raise RecipeError("split, seed or near-duplicate layout leakage")
        for group in recipe.smoke.groups:
            selected = [r for r in trials if r.scenario == group.scenario]
            if Counter(row.case for row in selected) != _branch_counts(group, purpose):
                raise RecipeError(f"incomplete branch allocation: {purpose}/{group.scenario}")
            members = {}
            for t in selected:
                members.setdefault(t.source, []).append(t.case)
            expected = Counter(
                (layout, tuple(sorted(branches)))
                for layout, _, branches in _patterns(group, purpose)
            )
            found = Counter(
                (owners[source][-1], tuple(sorted(values))) for source, values in members.items()
            )
            if expected != found:
                raise RecipeError(f"incomplete source contrasts: {purpose}/{group.scenario}")
        if purpose in SMOKE:
            segments += len(trials) * (2 if purpose in ("screen", "policy") else 1)
    if (
        segments != recipe.smoke.max_segments
        or segments * recipe.smoke.max_steps_per_segment > recipe.smoke.max_interaction_steps
    ):
        raise RecipeError("live source plan exceeds or misses its registered budget")


def _exclusions(record: dict) -> list:
    if type(record.get("excluded")) is not list:
        raise RecipeError("missing prior source exclusions")
    reserved = record["excluded"]
    for item in reserved:
        if (
            type(item) is not list
            or len(item) != 2
            or type(item[0]) is not int
            or not 1 <= item[0] < 2**32
            or type(item[1]) is not list
            or len(item[1]) != 7
            or type(item[1][0]) is not str
            or item[1][0] not in _FAMILIES.values()
            or any(type(b) is not bool for b in item[1][1:4])
            or any(type(n) is not int for n in item[1][4:])
        ):
            raise RecipeError("invalid prior source exclusion")
    return reserved


def resolve_sources(recipe: Recipe, settings: Settings, record: dict | None):
    """Recompute the live plan against one manifest, including any prior exclusions."""
    reserved = _exclusions(record) if record is not None else []
    plan = schedule(recipe, settings, reserved=reserved)
    expected = dict(
        recipe=recipe.digest,
        seed=settings.seed,
        excluded=reserved,
        partitions={p: [t.manifest() for t in tasks] for p, tasks in plan.items()},
    )
    if record is not None and json.dumps(expected, sort_keys=True) != json.dumps(
        record, sort_keys=True
    ):
        raise RecipeError("source plan differs from its deterministic allocation")
    exclusions = dict.fromkeys(_DIAGNOSTICS)
    exclusions.update(dict.fromkeys((seed, tuple(grid)) for seed, grid in reserved))
    expected["excluded"] = [[seed, list(grid)] for seed, grid in exclusions]
    return plan, expected


def load_sources(
    recipe: Recipe, settings: Settings, path: Path | None = None, *, allow_links: bool = False
):
    """Load a local source manifest, or generate one from the registered settings."""
    if path is None:
        return resolve_sources(recipe, settings, None)
    target = resolve_nonprivate_path(path) if allow_links else checked_path(path)
    with open_regular(target) as (stream, _):
        data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise RecipeError("source manifest too large")
    record = json.loads(data)
    if type(record) is not dict:
        raise RecipeError("expected a source manifest object")
    return resolve_sources(recipe, settings, record)


def read_schedule(recipe: Recipe, settings: Settings, path: Path | None = None):
    """Read a detached manifest, including local aliases, without registering a run."""
    return load_sources(recipe, settings, path, allow_links=True)[0]

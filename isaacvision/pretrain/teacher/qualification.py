"""Freeze a fully replayed development choice before screening fresh sources."""

from pathlib import Path

from isaacvision.config import Config
from isaacvision.gym.diagnostics.verify import render_settings, verified_evidence
from isaacvision.models.worldtoken.actions import ACTION_VERSION

from ..runtime.artifacts import digest, publish, verify_file
from ..runtime.sources import teacher_sources
from ..scenario.recipe import Recipe
from ..scenario.schedule import Trial
from .competition import collect_pairs, replay_pairs
from .live import VERSION, group_weights

STAGES = ("selection", "confirmation", "handoff")


def bindings(config: Config, recipe: Recipe, plan: dict[str, tuple[Trial, ...]]) -> dict:
    """Pin the running setup without hashing the user's game or exposing host paths."""
    if (
        config.pretrain.mode != "smoke"
        or config.runtime.control != "mod"
        or not config.display.hide_minimap
        or config.display.size != (854, 480)
        or config.display.max_render_scale != 1
    ):
        raise ValueError("comparison requires the approved smoke display")
    evidence = verified_evidence(config)
    return dict(
        recipe=recipe.digest,
        teacher=VERSION,
        code=evidence["sources"] | teacher_sources(),
        rendering=render_settings(config),
        actions=evidence["comparison_sha256"],
        dictionary=ACTION_VERSION,
        sources=digest({part: [t.manifest() for t in ts] for part, ts in plan.items()}),
        decision_ms=config.pretrain.decision_ms,
        baseline=config.admission.baseline_sha256,
    )


def _table(recipe: Recipe, stage: str, data, earlier):
    from .ranking import confirm, rank

    if stage == "selection":
        report = rank(data["pairs"], group_weights(recipe))
    elif stage == "confirmation":
        report = confirm(earlier["report"], data["pairs"], group_weights(recipe))
    elif stage == "handoff":
        report = earlier["report"]
        for pair in data["pairs"]:
            chosen = report["selected"][pair["group"]]
            if not any(side["teacher"] == chosen and side["qualified"] for side in pair["sides"]):
                raise ValueError(f"chosen teacher could not reproduce demonstration: {pair['key']}")
    else:
        raise ValueError("unexpected development comparison")
    return dict(
        stage=stage,
        bindings=data["bindings"],
        evidence=digest(data),
        previous=digest(earlier) if earlier is not None else None,
        report=report,
        passed=report["passed"],
        training_eligible=False,
        fallback="refuse_unknown_group",
        rematch_fraction=0.05,
    )


def audit(
    config: Config,
    recipe: Recipe,
    plan: dict[str, tuple[Trial, ...]],
    directory: Path,
    frozen: dict,
    *,
    through: str = "handoff",
):
    """Recompute every preceding match, selection and confirmation from immutable receipts."""
    previous = None
    for stage in STAGES[: STAGES.index(through) + 1]:
        data = replay_pairs(config, recipe, plan, directory, stage, bindings=frozen)
        previous = _table(recipe, stage, data, previous)
        verify_file(directory / stage / "table.json", expected=digest(previous))
        if not previous["passed"]:
            raise ValueError(f"teacher qualification gap: {previous['report']['gaps']}")
    return previous


def compare(
    config: Config,
    recipe: Recipe,
    plan: dict[str, tuple[Trial, ...]],
    directory: Path,
    stage: str,
    frozen: dict,
    *,
    deadline: float,
    retain: bool = False,
    progress=None,
):
    """Start exactly one bounded development round with all its prerequisites verified."""
    if any(
        directory.is_relative_to(p.resolve())
        for p in (config.paths.game_dir, config.paths.temp_dir, config.admission.baseline_file)
    ):
        raise ValueError("unsafe teacher archive")
    step = STAGES.index(stage)
    previous = (
        audit(config, recipe, plan, directory, frozen, through=STAGES[step - 1]) if step else None
    )
    collect_pairs(
        config,
        recipe,
        plan,
        directory,
        stage,
        deadline=deadline,
        bindings=frozen,
        retain=retain,
        progress=progress,
    )
    data = replay_pairs(config, recipe, plan, directory, stage, bindings=frozen)
    if frozen != bindings(config, recipe, plan):
        raise ValueError("comparison bindings changed during collection")
    table = _table(recipe, stage, data, previous)
    publish(directory / stage / "table.json", table)
    if not table["passed"]:
        raise ValueError(f"teacher qualification gap: {table['report']['gaps']}")
    return table

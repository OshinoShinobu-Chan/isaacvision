"""Operate a single local teacher, then reconstruct its decisions independently."""

from time import monotonic, monotonic_ns

from isaacvision.config import Config
from isaacvision.models.worldtoken.actions import ACTION_VERSION

from ..evaluation.live import Scorer
from ..evaluation.replay import checked_trace
from ..runtime.artifacts import canonical, digest
from ..scenario.live import Opening, capture
from ..scenario.recipe import Case, Recipe
from ..scenario.schedule import Trial
from .handoff import Projection, project_reviewed
from .live import VERSION, group_for, snapshot, suggest

_REFERENCE = ("positive_control", "inactive_control")


def _control(name: str, goal, observations, history: list[int]) -> int | None:
    """Exercise receipt publication with the independent rule-check controls."""
    j = len(history)
    if name == "inactive_control":
        return (4 if 8 <= j < 11 else 0) if j < 96 else None
    start = observations[0]
    if goal["verb"] in ("pickup", "try_open"):
        if len(history) >= 4 and history[-4:] == [0] * 4:
            return None
        index = 0 if goal["verb"] == "pickup" else 2
        if observations[-1]["counts"][index] != start["counts"][index]:
            return 0
        return 2 if start[goal["object"]][0] < start["player"][0] else 8
    if goal["verb"] == "switch":
        keys = [256, 0, 0, 8, 8, 8, 8, 0, 0]
    elif goal["verb"] == "strafe_fire":
        fire = 32 if start["enemy"][0] < start["player"][0] else 128
        keys = [fire | 1] * 3 + [fire | 4] * 3 + [fire] * 3 + [0] * 8 + [8] * 5 + [0] * 3
    else:
        raise ValueError("unsupported control task")
    return keys[j] if j < len(keys) else None


def _propose(name: str, goal: dict, views: list[dict], history: list[int]) -> int | None:
    if name in _REFERENCE:
        return _control(name, goal, views, history)
    return suggest(name, goal, views)


def _kind(trial: Trial, branch: Case, name: str) -> str:
    if name in branch.teachers:
        return "teacher"
    if trial.partition == "rules" and name in _REFERENCE:
        return "control"
    raise ValueError("unregistered candidate or control")


def observation_digest(records):
    """Identify the actual per-draw HUD, readiness and visual evidence checked live."""
    return digest(
        [
            {key: row[key] for key in ("rgb", "public", "valid", "checked_ns", "hud", "pixels")}
            for row in records
        ]
    )


def demonstrate(
    config: Config,
    recipe: Recipe,
    env,
    opening: Opening,
    name: str,
    *,
    deadline: float,
    store=None,
    observe=None,
    cancel=None,
    journal=None,
) -> tuple[dict, dict]:
    """Run a checked opening to release. The owning executor alone dispatches actions.

    ``observe`` runs locally on confirmed draws, with offset zero reserved for
    the opening and no label on the last image. ``store`` is a diagnostic
    failure sink and never constitutes a publication. ``journal`` records
    dispatched proposals even if the following receipt is missing or invalid.
    The worker returns its score and projection digest. Only the independent
    reader of the persisted trace can grant approval.
    """
    trial = opening.trial
    scorer = Scorer(trial, recipe)
    branch = scorer.case
    kind = _kind(trial, branch, name)
    records = list(opening.records)
    current = records[-1]
    goal = dict(branch.public_goal)
    views = [snapshot(current, opening=True)]
    group = group_for(views[0], goal)
    goal_ready = monotonic_ns()
    history, decisions = [], []
    if observe:
        observe(0, opening.rgb, current, None)
    while len(history) < branch.max_steps:
        if monotonic() >= deadline or (cancel and cancel()):
            raise TimeoutError("teacher interrupted before the next decision")
        begin = monotonic_ns()
        key = _propose(name, goal, views, history)
        end = monotonic_ns()
        if end - begin > config.pretrain.decision_ms * 1_000_000:
            raise TimeoutError("teacher decision exceeded the registered budget")
        if key is None:
            break
        decision = dict(
            source=current["j"], rgb=current["rgb"], suggested=key, begin_ns=begin, end_ns=end
        )
        if journal is not None:
            journal.append(dict(decision=decision, info=None))
        rgb, _, terminal, cut, info = env.step(key)
        if journal is not None:
            journal[-1].update(info=info, terminated=terminal, truncated=cut)
        if not info["valid"]:
            raise RuntimeError(f"teacher interrupted at a boundary: {info.get('reason')}")
        current = capture(
            env, rgb, info, geometry=goal.get("verb") in ("switch", "drop"), store=store
        )
        decisions.append(decision)
        records.append(current)
        history.append(info["received"])
        views.append(snapshot(current, opening=False))
        if observe:
            observe(len(history), rgb, current, decision)
    if not history or history[-1]:
        raise ValueError("missing segment or final release")
    trace = dict(
        kind=kind,
        trial=trial.manifest(),
        teacher=name,
        teacher_version=VERSION,
        group=group,
        actions=ACTION_VERSION,
        baseline=config.admission.baseline_sha256,
        goal=goal,
        goal_ready_ns=goal_ready,
        allowed=list(opening.allowed),
        summary=opening.summary,
        records=records,
        decisions=decisions,
        snapshots=views,
        observations=observation_digest(records),
    )
    offset = len(trial.setup)
    trace["score"] = scorer.score(records[offset:])
    return trace, _verdict(trace, trace["score"], project_reviewed(trace, offset))


def _verdict(trace: dict, score: dict, projection: Projection) -> dict:
    return dict(
        teacher=trace["teacher"],
        score=score,
        qualified=trace["kind"] == "teacher" and score["success"],
        seconds=(trace["records"][-1]["checked_ns"] - trace["goal_ready_ns"]) * 1e-9,
        projection=digest(projection),
        observations=trace["observations"],
    )


def _check_projection(trace: dict, offset: int) -> Projection:
    projection = project_reviewed(trace, offset)
    # Removing every private field and preparation draw must preserve the policy bytes.
    redacted = dict(
        goal=trace["goal"],
        allowed=trace["allowed"],
        records=[
            dict(
                public=row["public"],
                valid=row["valid"],
                info={"received": row["info"].get("received")},
            )
            for row in trace["records"][offset:]
        ],
    )
    if canonical(project_reviewed(redacted, 0)) != canonical(projection):
        raise ValueError("policy fields depend on private evaluation evidence")
    return projection


def review(config: Config, recipe: Recipe, trial: Trial, trace: dict) -> dict:
    """Recreate every suggestion from its visible past; reject changed or partial traces."""
    scorer, rows = checked_trace(config, recipe, trial, trace)
    if trace["kind"] != _kind(trial, scorer.case, trace["teacher"]):
        raise ValueError("changed teacher authorization")
    verdict, _ = review_projection(config, trace, scorer, rows)
    return verdict


def review_projection(
    config: Config, trace: dict, scorer: Scorer, rows: list[dict]
) -> tuple[dict, Projection]:
    """Reconstruct choices and the public projection for an already authorized teacher."""
    trial, branch = scorer.trial, scorer.case
    name = trace["teacher"]
    goal = dict(branch.public_goal)
    result = scorer.score(rows)
    if (
        trace["teacher_version"] != VERSION
        or canonical(trace["score"]) != canonical(result)
        or trace["observations"] != observation_digest(trace["records"])
    ):
        raise ValueError("teacher trace version, observations or score changed")
    views = [snapshot(rows[0], opening=True)]
    if group_for(views[0], goal) != trace["group"]:
        raise ValueError("unverified teacher group")
    history = []
    previous_begin = 0
    for decision, row in zip(trace["decisions"], rows[1:], strict=True):
        if (
            decision["suggested"] != _propose(name, goal, views, history)
            or decision["begin_ns"] <= previous_begin
            or decision["end_ns"] - decision["begin_ns"] > config.pretrain.decision_ms * 1_000_000
        ):
            raise ValueError("suggestion or decision time mismatch")
        previous_begin = decision["begin_ns"]
        history.append(row["info"]["received"])
        views.append(snapshot(row, opening=False))
    if (
        canonical(views) != canonical(trace["snapshots"])
        or len(history) < branch.max_steps
        and _propose(name, goal, views, history) is not None
    ):
        raise ValueError("teacher prefix incomplete or snapshots changed")
    projection = _check_projection(trace, len(trial.setup))
    return _verdict(trace, result, projection), projection

"""Deploy a frozen actor in its own game; no reference actions or samples are accepted."""

from time import monotonic, monotonic_ns

from isaacvision.models.worldtoken.actions import ACTION_VERSION
from isaacvision.models.worldtoken.history import counters

from ..runtime.artifacts import digest
from ..scenario.live import capture
from .live import Scorer
from .review import diagnostics, policy_score


def operate(
    config, recipe, env, opening, model, snapshot, *, observe, deadline, cancel, store, journal
):
    """Take one decision per fresh draw. Stop without manufacturing an extra release label."""
    import torch

    from isaacvision.models.worldtoken.actor import Actor

    trial = opening.trial
    scorer = Scorer(trial, recipe)
    branch = scorer.case
    goal = dict(branch.public_goal)
    rows, decisions = list(opening.records), []
    current = rows[-1]
    ready = monotonic_ns()
    actor = Actor(model, goal, opening.allowed, evidence_ns=current["checked_ns"], ready_ns=ready)
    boundary, reason = None, "limit"
    image = opening.rgb
    try:
        observe(0, image, current, None)
        for n in range(1, branch.max_steps + 1):
            if monotonic() >= deadline or cancel():
                raise TimeoutError("policy interrupted before the next decision")
            begin = monotonic_ns()
            choice = actor.decide(image, *counters(current), begin)
            decision = dict(
                choice,
                source=current["j"],
                rgb=current["rgb"],
                begin_ns=begin,
                end_ns=monotonic_ns(),
            )
            if monotonic() >= deadline or cancel():
                raise TimeoutError("policy interrupted before dispatch")
            key = decision["suggested"]
            journal.append(dict(decision=decision, info=None))
            image, _, end, cut, info = env.step(key)
            journal[-1].update(info=info, terminated=end, truncated=cut)
            if monotonic() >= deadline or cancel():
                raise TimeoutError("policy interrupted while awaiting receipt")
            if cut:
                raise ValueError("interrupted policy step")
            if end or info.get("transition"):
                reason = info["reason"] if end else info["transition"]
                boundary = dict(decision=decision, info=info)
                break
            actor.accept(info["received"])
            current = capture(
                env, image, info, geometry=goal.get("verb") in ("switch", "drop"), store=store
            )
            decisions.append(decision)
            rows.append(current)
            observe(n, image, current, decision)
    finally:
        actor.close()
    trace = dict(
        kind="policy",
        trial=trial.manifest(),
        actor=digest(snapshot),
        actions=ACTION_VERSION,
        baseline=config.admission.baseline_sha256,
        goal=goal,
        goal_ready_ns=ready,
        allowed=list(opening.allowed),
        summary=opening.summary,
        records=rows,
        decisions=decisions,
        boundary=boundary,
        stop=reason,
        training_eligible=False,
    )
    trace["score"] = policy_score(scorer, rows[len(trial.setup) :])
    return trace, dict(
        **diagnostics(trial, trace),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        cache_cleared=True,
    )

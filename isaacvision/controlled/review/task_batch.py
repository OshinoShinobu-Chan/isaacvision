"""Evaluate local diagnostic rules within a single independent replay pass."""

from copy import deepcopy
from dataclasses import asdict

from isaacvision.dataset.replay import (
    ReplayError,
    TaskRule,
    evidence_content,
    validate_labels,
)

from ..effects import target_inputs
from ..room.basic_room import room_rules
from ..world import player_templates
from ..world.basic_world import indicator_rule, world_rules

SCREEN = "TG-1-SCREEN"


def scene_rules(prove, *, player_report=None):
    """Build the individual rules, usable also outside the bundled audit."""
    return {**world_rules(prove), player_templates.TASK: player_templates.player_rule(
        prove, report=player_report), **room_rules(prove), target_inputs.TASK: indicator_rule(prove)}


def shared_rules(prove, evidence, replay, *, player_report=None):
    """Share measurements across task projections within this restore only.

    Labelers and validators use separate measurements. A proof is bound to
    exactly one frame and one replay context, and each consumer receives a
    copy. The returned rules must never be put into a persistent registry.
    """
    def build(report=None):
        data = rejection = None

        def shared(e, r):
            nonlocal data, rejection
            if e is not evidence or r is not replay:
                raise ReplayError("AL-FRM-01", "attempted to reuse another frame's measurements")
            if data is None and rejection is None:
                try:
                    data = prove(e, r)
                except ReplayError as exc:
                    rejection = exc.rule_id, exc.detail
            if rejection is not None:
                raise ReplayError(*rejection)
            return deepcopy(data)

        return scene_rules(shared, player_report=report)

    labeling, validating = build(player_report), build()
    return {k: TaskRule(rule.new_labeler, validating[k].validator) for k, rule in labeling.items()}


def task_checks(evidence, replay, rules, previous):
    """Measure one pass; ``audit_presentations`` compares both complete results.

    The enclosing inspector must have ablated every group on this restore.
    ``previous`` retains the first pass's labelers for this single frame so
    that a second pass cannot accidentally reuse a stateful labeler.
    """
    if next(iter(rules), None) != SCREEN or len(rules) > 65:
        raise ValueError("task checks require the screen gate first")
    sealed = evidence_content(evidence)
    results = {}
    for task, rule in rules.items():
        if task != SCREEN and (results[SCREEN]["status"] != "checked"
                               or results[SCREEN]["labels"]["screen"]["playable"] is not True):
            results[task] = {"status": "blocked", "rule": "AL-SCR-01"}
            continue
        label = rule.new_labeler()
        if previous.get(task) is label:
            raise ReplayError("AL-REP-01", "reused task labeler")
        previous[task] = label
        try:
            result = label(evidence, replay)
            expected = rule.validator(evidence, replay, deepcopy(result))
            checksum = validate_labels(result, expected)
            results[task] = {"status": "checked", "label_sha256": checksum, **asdict(result)}
        except ReplayError as exc:
            # Never turn a broken or non-reproducible restore into a local
            # negative task result, even if both labelers fail identically.
            if exc.rule_id in ("AL-REP-01", "AL-FRM-01", "AL-RPL-01", "AL-RPL-02", "AL-SYS-02"):
                raise
            results[task] = {"status": "rejected", "rule": exc.rule_id, "detail": exc.detail}
        if evidence_content(evidence) != sealed:
            raise ReplayError("AL-FRM-01", "task changed sealed frame evidence")
    return results

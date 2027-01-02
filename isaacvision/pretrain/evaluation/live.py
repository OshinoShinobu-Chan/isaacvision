"""Replay J835 task receipts, separate from observation and action selection."""

from itertools import pairwise

from isaacvision.gym.bridge.protocol import encode_seed

from ..runtime.artifacts import digest
from ..scenario.identity import check_receipt, recorded_draw
from ..scenario.permissions import permissions
from ..scenario.recipe import Recipe
from ..scenario.schedule import LIVE_EVALUATORS, Trial
from . import combat, ctrl, interaction

VERSION = "j835-events-v2"
_IMPL = {
    "pickup_v1": interaction.evaluate,
    "chest_v1": interaction.evaluate,
    "switch_drop_v1": ctrl.evaluate,
    "moving_hit_v1": combat.evaluate,
}


def judge(scenario: str, case: str, records: list[dict], *, max_steps: int) -> dict:
    """Evaluate already checked receipts or an explicitly synthetic rule fixture.

    This layer does not grant eligibility. The final observation is included
    even on the last allowed step. A separate attempted boundary can invalidate
    the episode, but never creates an extra supervision label.
    """
    steps = len(records) - 1
    name = LIVE_EVALUATORS[scenario]
    result = _IMPL[name](case, records)
    return dict(
        result,
        steps=steps,
        timeout=steps == max_steps and not result["success"],
        version=VERSION,
        evaluator=name,
    )


class Scorer:
    """Resolve the registered rules and permissions for one independent review.

    Notes:
        Only the trial and recipe identify the evaluator. The trace cannot
        supply its own case, permission list or step limit.

    Attributes:
        trial (Trial): The assigned live task.
        case (Case): Its registered goal, action groups and step limit.
        allowed (tuple[int, ...]): Authorized masks in classifier order.
    """

    def __init__(self, trial: Trial, recipe: Recipe) -> None:
        self.case = trial.binding(recipe)[1]
        self.trial = trial
        self.allowed = permissions(self.case.actions)

    def check_pair(self, before: dict, after: dict, key: int, ready_ns: int) -> None:
        """Admit one stored successor of an already verified draw."""
        recorded_draw(after)
        if (
            key not in self.allowed
            or after["audit"]["stamp"]["locked"] != before["audit"]["stamp"]["locked"]
            or after["audit"]["stamp"]["begin"] != before["audit"]["stamp"]["begin"]
        ):
            raise ValueError("unregistered key or discontinuous task clock")
        check_receipt(
            before["info"], after["info"], key, window=(ready_ns, after["public"]["observed_ns"])
        )

    def score(self, records: list[dict]) -> dict:
        """Interpret a nonempty sequence of admitted ordinary receipts."""
        trial, case = self.trial, self.case
        info = records[0]["info"]
        result = judge(trial.scenario, case.id, records, max_steps=case.max_steps)
        binding = dict(
            instance=info["instance"],
            segment=info["segment"],
            trial=trial.key,
            recipe=trial.recipe,
            goal=dict(case.public_goal),
            record_hash=digest(records),
        )
        return {**result, "binding": binding}


def score(trial: Trial, recipe: Recipe, records: list[dict]) -> dict:
    """Admit a standalone task record without a separate opening attestation."""
    scorer = Scorer(trial, recipe)
    try:
        if not 1 <= len(records) - 1 <= scorer.case.max_steps:
            raise ValueError("out-of-budget event record")
        first = records[0]
        state = recorded_draw(first)
        if (
            first["j"] != len(trial.setup)
            or state["seed"] != encode_seed(trial.seed)
            or not state["controls"]
            or state["paused"]
            or state["tick"] != first["audit"]["stamp"]["locked"] + first["j"]
        ):
            raise ValueError("missing task start or leaked preparation step")
        for before, after in pairwise(records):
            key = after["info"]["received"]
            if type(key) is not int:
                raise ValueError("non-integer action receipt")
            scorer.check_pair(before, after, key, before["checked_ns"])
        return scorer.score(records)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed task record") from exc

from copy import deepcopy
from time import monotonic, monotonic_ns
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.scenario.permissions import permissions
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher import rollout

CFG = load_config(DEFAULT_CONFIG)
RECIPE = load_recipe(CFG.pretrain.recipe)
TRIAL = schedule(RECIPE, CFG.pretrain)["selection"][0]


def _draw(j):
    checked = monotonic_ns()
    return dict(
        j=j,
        rgb=f"{j:032x}",
        public=dict(
            coins=int(j >= 10), bombs=1, keys=0, observed_ns=checked - 2, ready_ns=checked - 1
        ),
        valid=[True] * 3,
        checked_ns=checked,
        info=dict(ready_ns=checked - 1),
        hud={},
        audit={"secret": True},
        pixels={}
        if j
        else dict(
            golden_key=False,
            primary="dice",
            player=[200, 120],
            coin=[275, 120],
            key=[125, 120],
            rocks=[],
            golden_chest=None,
            projectile=None,
            enemy=None,
            backpack=False,
            card=False,
        ),
    )


@pytest.fixture
def session(monkeypatch):
    opening = SimpleNamespace(
        records=[_draw(0)], trial=TRIAL, allowed=permissions(("move",)), rgb=b"0", summary={}
    )
    commands = []
    ready = opening.records[0]["info"]["ready_ns"]

    def step(mask):
        commands.append(mask)
        info = dict(
            index=len(commands),
            received=mask,
            proposed=mask,
            selected=mask,
            dispatched=mask,
            valid=True,
            paired=True,
            selected_ns=monotonic_ns(),
            dispatched_ns=monotonic_ns(),
            response_ns=monotonic_ns(),
            source_ready_ns=ready,
        )
        return b"next", 0, False, False, info

    def capture(env, rgb, info, **_):
        nonlocal ready
        draw = _draw(info["index"])
        ready = draw["info"]["ready_ns"]
        return dict(draw, info=dict(info, ready_ns=ready))

    monkeypatch.setattr(rollout, "capture", capture)
    scorer = rollout.Scorer(TRIAL, RECIPE)
    monkeypatch.setattr(rollout.Scorer, "score", lambda self, rows: {"success": True})
    monkeypatch.setattr(rollout, "checked_trace", lambda *args: (scorer, args[-1]["records"]))
    return SimpleNamespace(step=step), opening, commands


def test_whole_rollout_has_one_more_draw_and_independent_suggestion_replay(session):
    env, opening, commands = session
    seen = []
    trace, worker_verdict = rollout.demonstrate(
        CFG,
        RECIPE,
        env,
        opening,
        "grid_fsm",
        deadline=monotonic() + 2,
        observe=lambda n, rgb, row, action: seen.append((n, action)),
    )
    assert commands == [8] * 10 + [0] * 4
    assert len(trace["records"]) == len(seen) == len(commands) + 1
    assert seen[0] == (0, None) and seen[1][1]["rgb"] == trace["records"][0]["rgb"]
    assert len(opening.records) == 1
    result = rollout.review(CFG, RECIPE, TRIAL, trace)
    assert result["qualified"] and result == worker_verdict
    for path, field, altered in (
        ("decisions", "suggested", 0),
        ("snapshots", "player", [42, 34]),
        ("records", "rgb", "0" * 31 + "1"),
    ):
        bad = deepcopy(trace)
        bad[path][0][field] = altered
        with pytest.raises(ValueError):
            rollout.review(CFG, RECIPE, TRIAL, bad)
    broken = deepcopy(trace)
    broken["score"]["success"] = False
    with pytest.raises(ValueError):
        rollout.review(CFG, RECIPE, TRIAL, broken)


def test_abort_no_unregistered_or_expired_task_can_issue_an_action(session):
    env, opening, commands = session
    for candidate in ("timing_fsm", "positive_control"):
        with pytest.raises(ValueError, match="unregistered"):
            rollout.demonstrate(CFG, RECIPE, env, opening, candidate, deadline=1e12)
    with pytest.raises(TimeoutError):
        rollout.demonstrate(CFG, RECIPE, env, opening, "direct_fsm", deadline=0)
    with pytest.raises(TimeoutError):
        rollout.demonstrate(
            CFG, RECIPE, env, opening, "direct_fsm", deadline=1e12, cancel=lambda: True
        )
    assert not commands


@pytest.mark.parametrize(
    ("terminal", "truncated", "boundary"),
    [
        (False, True, {"reason": "unpaired"}),
        (True, False, {"reason": "death"}),
        (False, False, {"transition": "room"}),
    ],
)
def test_interrupted_proposal_and_failure_receipt_remain_outside_the_training_path(
    session, terminal, truncated, boundary
):
    env, opening, commands = session
    send = env.step
    journal = []

    def cut(key):
        rgb, reward, done, cut, info = send(key)
        if len(commands) == 2:
            info.update(boundary, valid=False, paired=False)
            return rgb, reward, terminal, truncated, info
        return rgb, reward, done, cut, info

    env.step = cut
    with pytest.raises(RuntimeError, match="boundary"):
        rollout.demonstrate(CFG, RECIPE, env, opening, "grid_fsm", deadline=1e12, journal=journal)
    assert len(commands) == len(journal) == 2
    assert journal[1]["decision"]["suggested"] == journal[1]["info"]["received"] == 8
    assert journal[0]["info"]["valid"] and not journal[1]["info"]["valid"]
    assert journal[1]["truncated"] is truncated and journal[1]["terminated"] is terminal

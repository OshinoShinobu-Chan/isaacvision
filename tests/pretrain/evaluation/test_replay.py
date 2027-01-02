from copy import deepcopy

import pytest

from isaacvision.models.worldtoken.actions import ACTION_VERSION
from isaacvision.pretrain.evaluation import replay
from isaacvision.pretrain.runtime.artifacts import canonical, publish

from .test_live import _CFG, _COIN, _RECIPE, _row

_PLAN = {"rules": (_COIN,)}


def make_trace(monkeypatch):
    # The independent identity suite covers the complete cold-start attestation.
    start = {"frames": [{"x": 0.0}]}
    monkeypatch.setattr(replay, "summarize", lambda *a, **kw: deepcopy(start))
    records = [_row(0), _row(1)]
    packet = {
        "goal": dict(_COIN.binding(_RECIPE)[1].public_goal),
        "trial": _COIN.manifest(),
        "records": records,
        "actions": ACTION_VERSION,
        "baseline": _CFG.admission.baseline_sha256,
        "summary": deepcopy(start),
        "goal_ready_ns": 3,
        "decisions": [dict(source=0, suggested=8, rgb=records[0]["rgb"], begin_ns=3, end_ns=4)],
    }
    packet["score"] = replay.adjudicate(_CFG, _RECIPE, _COIN, packet)
    return packet


@pytest.fixture
def trace(monkeypatch):
    return make_trace(monkeypatch)


def test_replay_only_uses_original_draws_and_receipts(trace, tmp_path):
    path = tmp_path / "checked.json"
    checksum = publish(path, trace)
    assert replay.replay(_CFG, _RECIPE, _PLAN, path, expected=checksum) == trace["score"]
    with pytest.raises(ValueError, match="hash"):
        replay.replay(_CFG, _RECIPE, _PLAN, path, expected="0" * 64)
    path.write_bytes(canonical(trace) + b"\n")
    with pytest.raises(ValueError, match="canonical"):
        replay.replay(_CFG, _RECIPE, _PLAN, path)


def test_score_differences_follow_canonical_json_and_report_unpaired_events(trace, tmp_path):
    verdict = trace["score"]
    verdict["success"] = 1
    verdict["steps"] = 1.0
    pickup = verdict["events"].pop()
    path = tmp_path / "trace.json"
    checksum = publish(path, trace)
    with pytest.raises(replay.ScoreMismatch) as error:
        replay.replay(_CFG, _RECIPE, _PLAN, path, expected=checksum)
    assert canonical(error.value.report["differences"]) == canonical(
        {
            "/success": {"stored": 1, "recomputed": True},
            "/steps": {"stored": 1.0, "recomputed": 1},
            "/events/1": {"recomputed": pickup},
        }
    )


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("receipt", "proposal does not match"),
        ("missing_score", "invalid or unregistered trace"),
        ("null_score", "expected a stored score object"),
    ],
)
def test_invalid_evidence_precedes_score_comparison(trace, tmp_path, damage, reason):
    if damage == "receipt":
        trace["score"]["success"] = False
        trace["decisions"][0]["rgb"] = "wrong"
    elif damage == "missing_score":
        del trace["score"]
    else:
        trace["score"] = None
    path = tmp_path / "trace.json"
    publish(path, trace)
    with pytest.raises(ValueError, match=reason):
        replay.replay(_CFG, _RECIPE, _PLAN, path)


def test_a_standalone_score_cannot_accept_an_opening_without_task_receipts(trace):
    trace["decisions"].clear()
    trace["records"].pop()
    with pytest.raises(ValueError):
        replay.adjudicate(_CFG, _RECIPE, _COIN, trace)


@pytest.mark.parametrize(
    "group,field",
    [
        ("player", "reserve"),
        ("player", "damage_cooldown"),
        ("entities", "dead"),
        ("notices", "source_seed"),
    ],
)
def test_incomplete_native_rows_are_rejected_before_scoring(trace, group, field):
    body = trace["records"][1]["audit"][group]
    row = body if group == "player" else body[0]
    del row[field]
    with pytest.raises(ValueError, match=group):
        replay.checked_task(_CFG, _RECIPE, _COIN, trace)


@pytest.mark.parametrize(
    "path,replacement",
    [
        ("goal_ready_ns", 5),
        ("decisions.0.suggested", 0),
        ("decisions.0.rgb", "bad"),
        ("decisions.0.end_ns", 5),
        ("records.1.public.observed_ns", 5),
        ("decisions.0.source", 1),
        ("summary.frames.0.x", 5),
        ("trial.seed", 42),
        ("trial.partition", "train"),
        ("trial.case", "heart_full"),
        ("trial.case", "other"),
        ("score.completed", 2),
        ("score.binding.record_hash", "1" * 64),
        ("baseline", "foreign"),
        ("actions", ""),
        ("goal.object", "key"),
    ],
)
def test_replay_rejects_inconsistent_evidence(path, replacement, trace, tmp_path):
    *steps, key = path.split(".")
    node = trace
    for name in steps:
        node = node[int(name) if name.isdigit() else name]
    node[key] = replacement
    file = tmp_path / "altered.json"
    publish(file, trace)
    with pytest.raises(ValueError):
        replay.replay(_CFG, _RECIPE, _PLAN, file)

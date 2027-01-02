import json
from typing import Any

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.dashboard._protocol import state_bytes
from isaacvision.pretrain.dashboard.quality import restore, rows, summary, targets
from isaacvision.pretrain.data.windows import accounting
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule

CONFIG = load_config(DEFAULT_CONFIG)
RECIPE = load_recipe(CONFIG.pretrain.recipe)
PLAN = schedule(RECIPE, CONFIG.pretrain)
TARGETS = targets(PLAN, RECIPE)


def _cursor(episodes: Any = None) -> Any:
    result = accounting(PLAN, [])
    result["episodes"] = episodes or {}
    return result


def _trace(trial, *, scope, steps=3, success=False, received=None, boundary=None):
    policy = scope in ("preview", "initial", "short_train")
    kind = "policy" if policy else "teacher"
    received = received if received is not None else [0] * steps
    offset = len(trial.setup)
    records = [{"info": {}} for _ in range(offset)]
    records += [
        {"hud": {"keys": 1, "golden_key": False}, "info": {"received": None}},
        *({"info": {"received": value}} for value in received),
    ]
    trace = {
        "kind": kind,
        "trial": trial.manifest(),
        "goal": dict(trial.binding(RECIPE)[1].public_goal),
        "score": {
            "success": success,
            "steps": steps,
            "mistakes": 1,
            "recovery": 2,
            "metrics": {"contacts": 2, "attempts": 2},
        },
        "records": records,
        "decisions": [{}] * steps,
    }
    if policy:
        trace["boundary"] = boundary
    return trace


def test_summary_is_public_safe_and_scope_bound():
    trial = next(t for t in PLAN["train"] if t.scenario == "pickup")
    result = summary(trial, _trace(trial, scope="train"), "train")
    assert result["key"] == trial.key
    assert result["scope"] == "train"
    assert result["goal"] in {"coin", "key"}
    assert result["condition"] == "all"
    assert not {"seed", "source", "records", "recipe", "clock"} & result.keys()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    with pytest.raises(ValueError, match="frozen plan"):
        restore(TARGETS, [dict(result, scope="debug")], _cursor())


@pytest.mark.parametrize("ordinary", [0, 1])
def test_policy_boundary_counts_interaction_without_scoring_extra_step(ordinary):
    trial = PLAN["policy"][0]
    trace = _trace(
        trial,
        scope="initial",
        steps=ordinary,
        received=[8] * ordinary,
        boundary={"decision": {}},
    )
    result = summary(trial, trace, "initial", 0)
    assert result["steps"] == ordinary + 1
    assert result["completed"] == 0
    assert result["stops"] == 0


def test_all_scopes_and_policy_count_use_real_trace_contract():
    train_trial = PLAN["train"][0]
    teacher = summary(train_trial, _trace(train_trial, scope="train"), "train")
    assert teacher["attempts"] == 1
    assert teacher["steps"] == 3

    preview_trial = PLAN["preview"][0]
    preview = summary(preview_trial, _trace(preview_trial, scope="preview"), "preview")
    assert preview["attempts"] == 1
    assert preview["steps"] == 3

    policy_trial = PLAN["policy"][0]
    stopped = _trace(policy_trial, scope="initial", steps=2, received=[8, 0])
    stopped["boundary"] = None
    result = summary(policy_trial, stopped, "initial")
    assert result["steps"] == 2
    assert result["stops"] == 1
    with pytest.raises(ValueError, match="unique"):
        restore(TARGETS, [dict(result, steps=1)], _cursor())


@pytest.mark.parametrize(
    ("received", "released", "expected"),
    [
        ([], 0, 0),
        ([0], 0, 0),
        ([8, 0], 1, 1),
        ([8, 0, 4, 0], 2, 1),
        ([0, 8, 0], 1, 1),
    ],
)
def test_policy_stops_reuses_reviewed_release_count(received, released, expected):
    trial = PLAN["policy"][0]
    trace = _trace(trial, scope="initial", steps=len(received), received=received)
    assert summary(trial, trace, "initial", released)["stops"] == expected


def test_teacher_stops_keep_the_existing_receipt_edge_rule():
    trial = PLAN["train"][0]
    trace = _trace(trial, scope="train", steps=4, received=[0, 8, 0, 4])
    assert summary(trial, trace, "train")["stops"] == 1


def test_reject_changed_visible_group_or_impossible_counts_after_reload():
    trial = PLAN["train"][0]
    item = summary(trial, _trace(trial, scope="train"), "train")
    for field, value in (
        ("condition", "gold_icon"),
        ("attempts", 2),
        ("stops", 2),
        ("completed", True),
        ("mistakes", -1),
        ("key", "elsewhere"),
        ("steps", 97),
        ("recovery", True),
        ("recovery", -1),
        ("recovery", float("inf")),
        ("private_path", "/private"),
    ):
        with pytest.raises(ValueError):
            restore(TARGETS, [dict(item, **{field: value})], _cursor())
    cursor = _cursor({trial.key: {"committed": 4, "unique": 4}})
    for saved in ([], [item]):
        with pytest.raises(ValueError, match="coverage"):
            restore(TARGETS, saved, cursor)


def test_policy_pair_same_key_remains_scope_distinct():
    trial = PLAN["policy"][0]
    initial = summary(trial, _trace(trial, scope="initial", steps=1), "initial")
    short = summary(trial, _trace(trial, scope="short_train", steps=2), "short_train")
    assert initial["key"] == short["key"]
    cursor = _cursor()
    result = rows(TARGETS, restore(TARGETS, [initial, short], cursor), cursor)
    scopes = {item["scope"] for item in result if item["scene"] == trial.scenario}
    assert {"initial", "short_train"} <= scopes
    with pytest.raises(ValueError):
        restore(TARGETS, [initial, dict(initial)], cursor)


def test_both_policy_scopes_use_the_same_frozen_goal_lookup(monkeypatch):
    trial = PLAN["policy"][0]
    reviewed = [
        summary(trial, _trace(trial, scope=scope), scope) for scope in ("initial", "short_train")
    ]
    calls = []
    binding = type(trial).binding

    def bind(t, recipe):
        calls.append(t.key)
        return binding(t, recipe)

    monkeypatch.setattr(type(trial), "binding", bind)
    frozen = targets(PLAN, RECIPE)
    cursor = _cursor()
    restored = restore(frozen, reviewed, cursor)
    assert len(rows(frozen, restored, cursor)) == 2
    assert rows(frozen, restored, cursor) == rows(frozen, reviewed, cursor)
    assert calls.count(trial.key) == 1


def test_empty_rows_and_immediate_recovery():
    assert rows(TARGETS, [], _cursor()) == []
    trial = PLAN["preview"][0]
    trace = _trace(trial, scope="preview", steps=1, received=[8])
    trace["score"]["recovery"] = 0
    reviewed = [summary(trial, trace, "preview")]
    assert rows(TARGETS, reviewed, _cursor())[0]["recovery"] == 0


def test_rows_are_protocol_valid_and_use_committed_training_coverage():
    trial = PLAN["train"][0]
    reviewed = [summary(trial, _trace(trial, scope="train"), "train")]
    cursor = _cursor({trial.key: {"committed": 5, "unique": 3}})
    result = rows(TARGETS, reviewed, cursor)
    payload, _ = state_bytes({"quality": result}, now_ns=1)
    assert json.loads(payload)["quality"] == result
    item = next(
        row for row in result if row["scene"] == trial.scenario and row["layout"] == trial.layout
    )
    assert item["steps"] == 5
    assert item["unique"] == 3
    assert item["gap"] >= 0
    assert 0 <= item["target"] <= 1 and 0 <= item["actual"] <= 1
    assert "key" not in item
    assert item["sources"] == 1


def test_rows_deduplicates_sources_and_counts_covered_segments_for_gap():
    trials = [t for t in PLAN["train"] if t.scenario == "pickup"]
    # Same parent source may contain multiple public goal contrasts.
    pair = next((a, b) for a in trials for b in trials if a.source == b.source and a.key != b.key)
    reviewed = [summary(t, _trace(t, scope="train"), "train") for t in pair]
    cursor = _cursor({t.key: {"committed": 1, "unique": 1} for t in pair})
    result = rows(TARGETS, reviewed, cursor)
    rows_for_pair = [r for r in result if r["scope"] == "train"]
    assert len(rows_for_pair) == 2
    assert all(r["sources"] == 1 and r["gap"] > 0 for r in rows_for_pair)


def test_rows_reject_duplicate_or_foreign_summaries():
    trial = PLAN["train"][0]
    item = summary(trial, _trace(trial, scope="train"), "train")
    with pytest.raises(ValueError):
        restore(TARGETS, [item, item], _cursor())
    forged = dict(item, layout="detour" if trial.layout != "detour" else "clear_path")
    with pytest.raises(ValueError):
        restore(TARGETS, [forged], _cursor())


def test_chest_condition_requires_opening_hud():
    trial = next(t for t in PLAN["train"] if t.scenario == "chest")
    trace = _trace(trial, scope="train")
    trace["records"][0]["hud"] = {"keys": 0, "golden_key": True}
    assert summary(trial, trace, "train")["condition"] == "gold_icon"
    trace["records"][0]["hud"] = {"keys": 0, "golden_key": False}
    assert summary(trial, trace, "train")["condition"] == "no_key"
    trace["records"][0]["hud"] = {"keys": 1, "golden_key": False}
    assert summary(trial, trace, "train")["condition"] == "normal_key"


def test_saved_chest_summary_without_condition_keeps_aggregate_target():
    trial = next(t for t in PLAN["train"] if t.scenario == "chest")
    saved = dict(summary(trial, _trace(trial, scope="train"), "train"), condition="all")
    cursor = _cursor()
    (row,) = rows(TARGETS, restore(TARGETS, [saved], cursor), cursor)
    count = sum(t.scenario == "chest" and t.layout == trial.layout for t in PLAN["train"])
    assert row["condition"] == "all"
    assert row["target"] == count / len(PLAN["train"])


def test_chest_target_uses_fixed_quota_only_after_verified_hud():
    trial = next(t for t in PLAN["train"] if t.scenario == "chest" and t.case == "ordinary_key")
    trace = _trace(trial, scope="train", steps=1, received=[8])
    trace["records"][len(trial.setup)]["hud"] = {"keys": 1, "golden_key": False}
    reviewed = [summary(trial, trace, "train")]
    result = rows(
        TARGETS,
        reviewed,
        _cursor({trial.key: {"committed": 1, "unique": 1}}),
    )
    item = next(row for row in result if row["scope"] == "train")
    fixed = sum(
        candidate.scenario == trial.scenario
        and candidate.case == trial.case
        and candidate.layout == trial.layout
        for candidate in PLAN["train"]
    )
    assert item["condition"] == "normal_key"
    assert item["target"] == fixed / len(PLAN["train"])

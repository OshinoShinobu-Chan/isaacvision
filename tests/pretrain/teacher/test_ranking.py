import json
from copy import deepcopy

import pytest

from isaacvision.pretrain.evaluation.summary import AttemptScore
from isaacvision.pretrain.teacher.ranking import MatchedPair, MatchedSide, confirm, rank

_CLEAR = "pickup.coin.clear"
_DETOUR = "pickup.coin.detour"
_WEIGHTS = {_CLEAR: 9, _DETOUR: 1}
_TEACHERS = ["z_first", "a_second"]


def _score(steps=10, *, success=True, completed=None, mistakes=0, damage=0, recovery=1):
    return AttemptScore(
        success=success,
        reason="completed" if success else "wrong_target",
        mistakes=mistakes,
        completed=(steps if completed is None else completed) if success else None,
        recovery=recovery,
        steps=steps,
        timeout=False,
        metrics={"player_damage": damage} if damage else {},
    )


def _side(teacher, score, *, qualified=None, seconds=1.0) -> MatchedSide:
    if qualified is None:
        qualified = score is not None and score["success"]
    return MatchedSide(teacher=teacher, score=score, seconds=seconds, qualified=qualified)


def _pair(group, source, first, second, *, key=None, reverse=False) -> MatchedPair:
    def side(teacher, result):
        if isinstance(result, int):
            result = _score(result)
        if result is None or "success" in result:
            return _side(teacher, result)
        return _side(teacher, **result)

    sides = [
        side(teacher, result) for teacher, result in zip(_TEACHERS, (first, second), strict=True)
    ]
    return MatchedPair(
        key=key or f"{group}.{source}",
        source=source,
        scenario=group.split(".")[0],
        group=group,
        teachers=_TEACHERS.copy(),
        sides=sides[::-1] if reverse else sides,
    )


def test_specialists_beat_fixed_with_production_weights_and_full_source_holdout():
    pairs = [
        _pair(group, source, first, second, reverse=index == 1)
        for group, first, second in [(_CLEAR, 10, 13), (_DETOUR, 30, 10)]
        for index, source in enumerate(("same_parent_1", "same_parent_2"))
    ]
    report = rank(pairs, _WEIGHTS)
    assert report["passed"]
    assert report["selected"] == {_CLEAR: "z_first", _DETOUR: "a_second"}
    assert report["backups"] == {_CLEAR: ["a_second"], _DETOUR: ["z_first"]}
    assert report["weights"] == pytest.approx({_CLEAR: 0.9, _DETOUR: 0.1})
    rule = report["scenarios"]["pickup"]
    assert rule["strategy"] == "grouped"
    assert rule["fixed"] == "z_first"
    folds = rule["leave_one_out"]["folds"]
    held = folds["same_parent_1"]["groups"]
    for group in (_CLEAR, _DETOUR):
        assert held[group]["training_sources"] == ["same_parent_2"]
        assert held[group]["held_pairs"] == [f"{group}.same_parent_1"]
    comparison = rule["leave_one_out"]["comparison"]
    assert comparison["status"] == "ok"
    assert comparison["equal"]["deltas"]["task_steps"]["delta"] == -10
    assert comparison["weighted"]["deltas"]["task_steps"]["delta"] == pytest.approx(-2)
    assert comparison["weakest"]["second"]["group"] == _DETOUR
    assert report["oracle"]["extra_steps"] == 86
    assert report["oracle"]["extra_qualified"] == 0
    assert report["oracle"]["oracle_minus_selected"]["task_steps"]["delta"] == 0
    assert rank(pairs[::-1], _WEIGHTS) == report
    assert rank(pairs, {_CLEAR: 1.62e308, _DETOUR: 1.8e307}) == report
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_apparent_specialist_loses_when_a_whole_parent_is_held_out():
    pairs = [
        _pair(_CLEAR, "left", 10, 4),
        _pair(_CLEAR, "right", 10, 15),
        _pair(_DETOUR, "left", 5, 75),
        _pair(_DETOUR, "right", 5, 75),
    ]
    report = rank(pairs, _WEIGHTS)
    rule = report["scenarios"]["pickup"]
    assert rule["grouped"][_CLEAR] == "a_second"
    assert rule["strategy"] == "fixed"
    assert report["selected"] == {_CLEAR: "z_first", _DETOUR: "z_first"}
    loo = rule["leave_one_out"]
    assert loo["folds"]["left"]["groups"][_CLEAR]["grouped"] == "z_first"
    assert loo["folds"]["right"]["groups"][_CLEAR]["grouped"] == "a_second"
    assert loo["comparison"]["groups"][_CLEAR]["deltas"]["task_steps"]["delta"] == 2.5
    assert report["oracle"]["oracle_minus_selected"]["task_steps"]["delta"] == -1.5
    assert report["groups"][_CLEAR]["matchups"] == [
        dict(first="z_first", second="a_second", wins=1, ties=0, losses=1)
    ]


def test_no_teacher_covers_both_groups_and_rejected_success_does_not_qualify():
    pairs = [
        _pair(_CLEAR, "one", None, 20),
        _pair(_CLEAR, "two", 1, 20),
        _pair(_DETOUR, "one", 10, dict(score=_score(1), qualified=False)),
        _pair(_DETOUR, "two", 10, 1),
    ]
    report = rank(pairs, _WEIGHTS)
    assert report["passed"]
    assert report["selected"] == {_CLEAR: "a_second", _DETOUR: "z_first"}
    assert report["qualified"] == {_CLEAR: ["a_second"], _DETOUR: ["z_first"]}
    rule = report["scenarios"]["pickup"]
    assert rule["fixed"] is None
    assert rule["leave_one_out"]["folds"]["two"]["fixed"] == "a_second"
    clear = report["groups"][_CLEAR]["candidates"]["z_first"]
    assert (clear["started"], clear["completion_rate"], clear["unknown"]) == (2, 0.5, 1)
    assert clear["all_seconds"]["count"] == 2
    assert clear["success_seconds"]["count"] == 1
    assert clear["task_steps"]["count"] == 1
    assert clear["ranking_metrics"]["recovery_steps"] == 49
    detour = report["groups"][_DETOUR]["candidates"]["a_second"]
    assert detour["completion_rate"] == 1
    assert detour["qualified_attempts"] == 1
    assert detour["rejected_successes"] == 1
    assert report["oracle"]["extra_steps"] is None
    assert report["oracle"]["known_extra_steps"] == 3
    assert report["oracle"]["pairs_with_known_extra_steps"] == 3


def test_wall_clock_and_registration_do_not_invent_a_start_win():
    pairs = [
        _pair(
            _CLEAR,
            "one",
            dict(score=_score(6), seconds=4),
            dict(score=_score(6), seconds=1),
            reverse=True,
        )
    ]
    report = rank(pairs, {_CLEAR: 1})
    assert report["selected"] == {_CLEAR: "z_first"}
    assert report["starts"][0]["matchups"][0]["result"] == "tie"
    assert report["starts"][0]["oracle"] == "z_first"
    assert report["groups"][_CLEAR]["candidates"]["z_first"]["success_seconds"]["mean"] == 4


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_score(20, mistakes=0, damage=2), _score(5, mistakes=1)),
        (_score(20, damage=0, recovery=None), _score(5, damage=1)),
        (_score(20, recovery=1), _score(5, recovery=None)),
        (_score(20, completed=2), _score(5, completed=3)),
        (_score(10, completed=2), _score(20, completed=2)),
    ],
)
def test_ranking_uses_lexicographic_evaluator_metrics(first, second):
    report = rank([_pair(_CLEAR, "one", first, second)], {_CLEAR: 1})
    assert report["selected"] == {_CLEAR: "z_first"}
    assert report["starts"][0]["matchups"][0]["result"] == "win"


def test_missing_and_single_candidate_fail_but_screen_single_source_is_insufficient_only_for_loo():
    only = _pair(_CLEAR, "one", 10, 12)
    single_candidate: MatchedPair = {
        **only,
        "teachers": [only["teachers"][0]],
        "sides": only["sides"][:1],
    }
    report = rank([single_candidate], _WEIGHTS)
    assert not report["passed"]
    assert report["selected"] == {}
    assert report["gap_details"] == {_CLEAR: "single_candidate", _DETOUR: "missing_pairs"}
    screen = rank([only, _pair(_DETOUR, "one", 30, 20), _pair(_DETOUR, "two", 30, 20)], _WEIGHTS)
    assert screen["passed"]
    rule = screen["scenarios"]["pickup"]
    assert rule["strategy"] == "fixed"
    loo = rule["leave_one_out"]
    assert loo["folds"]["one"]["groups"][_CLEAR] == {
        "status": "insufficient",
        "training_sources": [],
        "held_pairs": [only["key"]],
        "grouped": None,
    }
    assert loo["comparison"]["status"] == "insufficient"
    assert loo["comparison"]["groups"][_CLEAR]["deltas"]["task_steps"]["delta"] is None
    assert loo["comparison"]["groups"][_DETOUR]["status"] == "ok"


def test_confirmation_freezes_winner_filters_backups_and_never_heals_a_gap():
    pairs = [_pair(_CLEAR, "selection_1", 8, 12), _pair(_DETOUR, "selection_2", 9, 14)]
    report = rank(pairs, _WEIGHTS)
    frozen = deepcopy(report)
    other = [
        _pair(_CLEAR, "confirm_1", _score(8, success=False), 10, reverse=True),
        _pair(_DETOUR, "confirm_2", 9, None),
    ]
    confirmed = confirm(report, other, {_CLEAR: 0.9, _DETOUR: 0.1})
    assert report == frozen
    assert not confirmed["passed"]
    assert confirmed["selected"] == frozen["selected"]
    assert confirmed["qualified"] == {_CLEAR: ["a_second"], _DETOUR: ["z_first"]}
    assert confirmed["backups"] == {_CLEAR: ["a_second"], _DETOUR: []}
    assert confirmed["gaps"] == [_CLEAR]
    assert confirmed["gap_details"] == {_CLEAR: "selected_not_confirmed"}
    delta = confirmed["confirmation"]["selected_vs_alternatives"][_CLEAR]["a_second"]
    assert delta["completion_rate"] == dict(delta=-1, sources=1, pairs=1, ci95=None)
    assert delta["completion_steps"] == dict(delta=None, sources=0, pairs=0, ci95=None)
    assert confirmed["confirmation"]["oracle"]["extra_qualified"] == 1
    missing = confirm(report, other[:1], _WEIGHTS)
    assert missing["gap_details"][_DETOUR] == "missing_pairs"
    assert missing["selected"][_DETOUR] == "z_first"
    assert not confirm(rank(pairs[:1], _WEIGHTS), other, _WEIGHTS)["passed"]


def test_confirmation_resamples_parents_with_every_paired_contrast_and_is_repeatable():
    weights = {_CLEAR: 1}
    report = rank([_pair(_CLEAR, "select_a", 4, 5), _pair(_CLEAR, "select_b", 4, 5)], weights)
    pairs = [
        _pair(_CLEAR, source, first, second, key=f"{source}-{index}")
        for source, first, second in [
            ("confirm_a", 4, 5),
            ("confirm_b", 4, 3),
        ]
        for index in range(8)
    ]
    confirmed = confirm(report, pairs, weights)
    assert confirmed["passed"]
    assert confirmed["selected"] == {_CLEAR: "z_first"}
    delta = confirmed["confirmation"]["selected_vs_alternatives"][_CLEAR]["a_second"]
    assert delta["task_steps"] == dict(delta=0, sources=2, pairs=16, ci95=[-1, 1])
    assert delta["completion_rate"] == dict(delta=0, sources=2, pairs=16, ci95=[0, 0])
    assert confirm(report, pairs[::-1], weights) == confirmed
    with pytest.raises(ValueError, match="original selection report"):
        confirm(confirmed, pairs, weights)


def test_confirmation_compares_both_frozen_rules_without_recomputing_either():
    selection = [
        _pair(group, source, first, second)
        for group, first, second in [(_CLEAR, 10, 13), (_DETOUR, 30, 10)]
        for source in ("sel1", "sel2")
    ]
    independent = [
        _pair(group, source, first, second)
        for group, first, second in [(_CLEAR, 10, 5), (_DETOUR, 10, 30)]
        for source in ("conf1", "conf2")
    ]
    report = confirm(rank(selection, _WEIGHTS), independent, _WEIGHTS)
    assert report["passed"]
    assert report["selected"] == {_CLEAR: "z_first", _DETOUR: "a_second"}
    assert report["qualified"] == {_CLEAR: _TEACHERS, _DETOUR: _TEACHERS[::-1]}
    comparison = report["confirmation"]["policy_comparisons"]["pickup"]
    assert comparison["weighted"]["deltas"]["task_steps"] == dict(
        delta=2, sources=2, pairs=4, ci95=[2, 2]
    )


def test_confirmation_rejects_overlapping_sources_changed_candidates_and_weight_changes():
    first = _pair(_CLEAR, "shared", 4, 5)
    other = _pair(_DETOUR, "other", 4, 5)
    report = rank([first, other], _WEIGHTS)
    with pytest.raises(ValueError, match="shares a selection source"):
        confirm(report, [_pair(_DETOUR, "shared", 4, 5)], _WEIGHTS)
    new = _pair(_CLEAR, "new", 4, 5)
    with pytest.raises(ValueError, match="production weights"):
        confirm(report, [new], {_CLEAR: 1, _DETOUR: 1})
    with pytest.raises(ValueError, match="registration differs"):
        confirm(report, [{**new, "teachers": _TEACHERS[::-1]}], _WEIGHTS)


def test_ranking_rejects_unplanned_groups_and_inconsistent_registration_within_a_group():
    pair = _pair(_CLEAR, "one", 4, 5)
    with pytest.raises(ValueError, match="unexpected production group"):
        rank([pair], {_DETOUR: 1})
    other = _pair(_CLEAR, "two", 4, 5)
    other["teachers"].reverse()
    with pytest.raises(ValueError, match="inconsistent scenario or teacher registration"):
        rank([pair, other], _WEIGHTS)

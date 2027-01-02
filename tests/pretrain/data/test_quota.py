import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from isaacvision.pretrain.data.quota import (
    Cell,
    QuotaCatalog,
    QuotaScheduler,
    SourcePurpose,
    SourceTable,
    ValidationObservation,
    Window,
    evaluate_validation,
    exercise,
    recommend_weights,
    review_adjustment,
    window_from_score,
)
from isaacvision.pretrain.evaluation.catalog import exercise as exercise_evaluator
from isaacvision.pretrain.scenario.recipe import Recipe, load_recipe

_RECIPE = load_recipe(Path(__file__).parents[3] / "recipes" / "pretraining.toml")


def _recipe(
    scenarios: Iterable[tuple[int, str, Sequence[str], Sequence[str]]],
    digest: str = "fixture",
    *,
    families=None,
) -> Recipe:
    example = _RECIPE.scenarios[0]
    scenarios = tuple(scenarios)
    return replace(
        _RECIPE,
        digest=digest,
        families=families or {"pair": tuple(reversed([s[0] for s in scenarios]))},
        scenarios=tuple(
            replace(
                example,
                primary_skill=skill,
                name=name,
                layout=tuple(layouts),
                cases=tuple(replace(example.cases[0], id=case) for case in cases),
            )
            for skill, name, layouts, cases in scenarios
        ),
    )


@pytest.fixture
def catalog():
    recipe = _recipe(
        [(1, "first", ("left", "right"), ("a", "b")), (2, "second", ("left",), ("a",))]
    )
    a_left, a_right = Cell(1, "a", "left"), Cell(1, "a", "right")
    recordings = {
        "first": ("old", a_left),
        "other-recording": ("old", a_left),
        "release": ("release", a_left),
        "fresh": ("fresh", a_left),
        "new_layout": ("new_layout", a_right),
        "new_case": ("new_case", Cell(1, "b", "left")),
        "second": ("second", Cell(2, "a", "left")),
        "recording": ("recording", a_left),
        "other": ("recording", a_right),
        "record": ("record", a_left),
        "big": ("big", a_left),
        "a": ("a", a_left),
    }
    purposes: dict[str, SourcePurpose] = {group: "train" for group, _ in recordings.values()}
    purposes.update(one="validation", two="validation", three="validation", test="test")
    for skill, case in ((1, "a"), (1, "b"), (2, "a")):
        for source in ("one", "two", "three", "test"):
            recordings[_validation_recording(skill, case, source)] = (
                source,
                Cell(skill, case, "left"),
            )
    return QuotaCatalog(recipe, sources=SourceTable(purposes, recordings))


def _validation_recording(skill, case, source):
    return f"{skill}.{case}:{source}"


def _outcome(skill, case, source, completed, **metrics):
    return ValidationObservation(
        skill,
        case,
        source,
        completed,
        recording=_validation_recording(skill, case, source),
        **metrics,
    )


def _window(cell, recording, steps, *, source=None, critical=()):
    return Window(cell, source or recording, recording, tuple(steps), critical)


def test_hierarchy_rotates_ties_and_restores_rotation(catalog):
    scheduler = QuotaScheduler(catalog, 5)
    first = scheduler.quota
    assert first == {
        Cell(1, "a", "left"): 1,
        Cell(1, "a", "right"): 1,
        Cell(1, "b", "left"): 1,
        Cell(1, "b", "right"): 0,
        Cell(2, "a", "left"): 2,
    }
    next_round = scheduler.next_round(5)
    assert next_round.quota == {
        Cell(1, "a", "left"): 1,
        Cell(1, "a", "right"): 0,
        Cell(1, "b", "left"): 0,
        Cell(1, "b", "right"): 1,
        Cell(2, "a", "left"): 3,
    }
    restored = QuotaScheduler.restore(catalog, json.loads(json.dumps(next_round.checkpoint())))
    assert restored.quota == next_round.quota
    assert restored.next_round(5).quota == next_round.next_round(5).quota
    allocation = scheduler.report()["rounding"]
    assert allocation[1]["children"][0]["exact_steps"] == "5/2"
    assert allocation[1]["children"][0]["rounding_delta"] == "1/2"


def test_family_partition_and_exact_weight():
    recipe = _recipe(
        [(i, f"scenario{i}", ("left",), ("a",)) for i in range(1, 4)],
        families={"small": (1,), "big": (2, 3)},
    )
    catalog = QuotaCatalog(recipe)
    assert catalog.initial_weights == {1: Fraction(5, 12), 2: Fraction(7, 24), 3: Fraction(7, 24)}
    assert {
        name: row["quota"] for name, row in QuotaScheduler(catalog, 24).report()["families"].items()
    } == {
        "small": 10,
        "big": 14,
    }


def test_first_seen_actions_layouts_sources_and_reserved_debt(catalog):
    scheduler = QuotaScheduler(catalog, 80)
    a_left, a_right, b_left, _, second = catalog.cells
    common = _window(a_left, "first", range(4), source="old")
    first = scheduler.schedule([common])
    assert first is not None
    assert first.window == common
    scheduler.commit([first.id])

    critical = _window(a_left, "release", range(4), critical=((3, "released"),))
    untouched = _window(b_left, "new_case", range(4))
    lease = scheduler.schedule([critical, untouched])
    assert lease is not None and lease.window == untouched
    lease = scheduler.schedule([_window(a_right, "new_layout", [0]), critical])
    assert lease is not None and lease.window == critical
    reused = _window(a_left, "other-recording", range(4), source="old")
    fresh = _window(a_left, "fresh", range(4))
    lease = scheduler.schedule([reused, fresh])
    assert lease is not None and lease.window == fresh
    assert scheduler.debt(a_left) == -2
    lease = scheduler.schedule([reused, _window(second, "second", range(7))])
    assert lease is not None and lease.window.cell == second
    assert scheduler.report()["critical_targets"] == []


def test_overlap_cap_actual_subsets_and_update_weight(catalog):
    scheduler = QuotaScheduler(catalog, 80)
    left, right = catalog.cells[:2]
    long = _window(left, "recording", range(8))
    leases = [scheduler.reserve(long) for _ in range(4)]
    with pytest.raises(ValueError, match="no reusable"):
        scheduler.reserve(long)

    overlap = _window(left, "recording", range(4, 12), critical=((7, "hold"), (11, "release")))
    remaining = scheduler.reserve(overlap)
    assert remaining.window.loss_steps == (8, 9, 10, 11)
    assert remaining.window.critical_steps == ((11, "release"),)
    scheduler.release(leases.pop().id)
    assert scheduler.reserve(overlap).window.loss_steps == (4, 5, 6, 7, 8, 9, 10, 11)
    first = leases[0].id
    with pytest.raises(ValueError, match="unique subset"):
        scheduler.commit([first], actual={first: [0, 0]})
    with pytest.raises(ValueError, match="no effective targets"):
        scheduler.commit([first], actual={first: []})
    with pytest.raises(ValueError, match="ownership changed"):
        scheduler.reserve(_window(right, "recording", [0]))
    assert scheduler.report()["totals"]["committed"] == 0
    short = scheduler.reserve(_window(right, "other", (11, 15), source="recording"))
    scheduler.commit([first, short.id], actual={first: (0, 3, 4, 5, 6, 7), short.id: (15,)})
    scheduler.commit([leases[1].id])
    with pytest.raises(ValueError, match="unique, live leases"):
        scheduler.commit([first])

    report = scheduler.report()
    assert report["totals"]["committed"] == 15
    assert report["totals"]["deduplicated"] == 9
    assert report["totals"]["independent_sources"] == 1
    assert report["totals"]["reuse_rate"] == "2/5"
    assert report["skills"]["1"]["mean_update_share"] == "1"
    assert report["cells"][1]["committed_share"] == "1/15"
    assert report["cells"][1]["mean_update_share"] == "1/14"


def test_signed_debt_carries_without_spending_beyond_round_budget(catalog):
    scheduler = QuotaScheduler(catalog, 12)
    cell = catalog.cells[0]
    lease = scheduler.schedule([_window(cell, "record", range(4))])
    assert lease is not None
    assert scheduler.debt(cell) == -2
    assert scheduler.remaining_steps == 8
    with pytest.raises(ValueError, match="round budget"):
        scheduler.reserve(_window(cell, "big", range(9)))
    with pytest.raises(ValueError, match="pending leases"):
        scheduler.next_round(12)
    scheduler.commit([lease.id])
    following = scheduler.next_round(12)
    assert following.debt(cell) == following.quota[cell] - 2
    assert following.report()["totals"]["carry"] == 8
    assert following.schedule([_window(cell, "record", range(1))]) is None
    assert following.reserve(_window(cell, "record", range(4))).window.loss_steps == (0, 1, 2, 3)


def test_checkpoint_releases_half_update_and_rejects_bad_metadata(catalog):
    scheduler = QuotaScheduler(catalog, 80)
    cell = catalog.cells[0]
    overlap = _window(cell, "a", range(4))
    base = scheduler.reserve(overlap)
    scheduler.commit([base.id])
    scheduler.record_attempt(cell, reason="rejected")
    scheduler.record_attempt(cell, usable_steps=4)
    held = scheduler.schedule([overlap])
    assert held is not None

    raw = json.dumps(scheduler.checkpoint())
    restored = QuotaScheduler.restore(catalog, json.loads(raw))
    assert restored.released_on_restore == 1
    assert restored.debt(cell) == scheduler.debt(cell, include_reserved=False)
    assert restored.report()["totals"]["committed"] == 4
    assert restored.estimate(cell, segment_budget=20)["qualification_rate"] == "1/2"
    with pytest.raises(ValueError, match="unique, live leases"):
        restored.commit([held.id])
    replacement = restored.schedule([overlap])
    assert replacement is not None
    assert replacement.window == held.window and replacement.id > held.id

    for key, value, match in (
        ("version", True, "unsupported checkpoint"),
        ("recipe_digest", "other", "different recipe"),
        ("rotation", {"families": 99}, "invalid rounding rotation"),
        ("next_lease", held.id, "reissue"),
        ("weights", {"1": "1/2"}, "cover all primary skills"),
        ("weights", {"1": "1/4", "2": "3/4"}, "floor or cap"),
        ("commits", [], "progress does not match"),
        ("commits", [[scheduler.checkpoint()["commits"][0][0]] * 5], "reuse cap|no reusable"),
    ):
        damaged = json.loads(raw)
        damaged[key] = value
        with pytest.raises(ValueError, match=match):
            QuotaScheduler.restore(catalog, damaged)
    damaged = json.loads(raw)
    damaged["commits"][0][0][3][0] = False
    with pytest.raises(ValueError, match="loss step must be an integer"):
        QuotaScheduler.restore(catalog, damaged)
    damaged = json.loads(raw)
    damaged["attempts"][0][1][0] = [0, ""]
    with pytest.raises(ValueError, match="nonempty rejection reason"):
        QuotaScheduler.restore(catalog, damaged)


def test_supply_estimate_probes_caps_and_reports_shortages(catalog):
    scheduler = QuotaScheduler(catalog, 160, attempt_lookback=3)
    cell, no_supply = catalog.cells[:2]
    assert scheduler.estimate(cell, segment_budget=1)["segments_to_dispatch"] == 1
    scheduler.record_attempt(no_supply, reason="rejected")
    missing = scheduler.estimate(no_supply, segment_budget=10)
    assert (missing["status"], missing["missing_steps"]) == ("zero_qualification", 20)
    scheduler.record_attempt(cell, usable_steps=6)
    scheduler.record_attempt(cell, usable_steps=10)
    scheduler.record_attempt(cell, reason="timeout")
    assert scheduler.estimate(cell, segment_budget=6)["status"] == "timeout"
    scheduler.record_attempt(cell, usable_steps=5)
    estimate = scheduler.estimate(cell, segment_budget=2)
    assert (estimate["qualification_rate"], estimate["mean_usable_steps"]) == ("2/3", "15/2")
    assert estimate["segments_required"] == 4
    assert estimate["segments_to_dispatch"] == 2
    assert estimate["limited_by_budget"]
    assert scheduler.estimate(cell, segment_budget=0)["status"] == "budget_exhausted"


def test_validation_balances_cases_and_rejects_source_leakage(catalog):
    samples = [
        _outcome(1, "a", "one", True, false_trigger=False),
        _outcome(1, "a", "two", True, false_trigger=True),
        _outcome(1, "a", "three", True),
        _outcome(1, "b", "one", False, released=False),
        _outcome(1, "b", "two", False, recovered=True),
    ]
    result = evaluate_validation(catalog, 0, samples, min_sources_per_case=2)
    assert result.rates == {1: Fraction(1, 2)}
    assert result.evidence[1, "a"]["false_trigger"]["rate"] == Fraction(1, 2)
    assert result.evidence[1, "b"]["released"]["rate"] == 0
    assert result.weakest == 1
    assert not result.family_rates
    with pytest.raises(ValueError, match="duplicate independent source"):
        evaluate_validation(catalog, 0, [*samples, samples[0]], min_sources_per_case=2)
    with pytest.raises(ValueError, match="not eligible for validation"):
        evaluate_validation(
            catalog,
            0,
            [_outcome(1, "a", "test", True)],
            min_sources_per_case=2,
        )


def test_adaptation_checks_two_rounds_coverage_and_decline(catalog):
    def validate(index, a=True, b=True, *, omit=False):
        samples = [
            _outcome(1, "a", "one", a),
            _outcome(2, "a", "one", True),
        ]
        if not omit:
            samples.append(_outcome(1, "b", "one", b))
        return evaluate_validation(catalog, index, samples, min_sources_per_case=1)

    stable = validate(0)
    previous, current = validate(1, b=False), validate(2, b=False)
    targets = {1: Fraction(1, 2), 2: Fraction(1, 2)}

    def recommend(first, second, coverage=(1,)):
        return recommend_weights(
            catalog,
            first,
            second,
            targets=targets,
            stable=stable,
            decline_tolerance=Fraction(1, 4),
            coverage_confirmed=coverage,
        )

    initial = catalog.initial_weights
    adjusted, gaps = recommend(previous, current)
    assert gaps == {1: Fraction(1, 2)}
    assert adjusted == {1: Fraction(3, 5), 2: Fraction(2, 5)}
    for first, second in [
        (stable, previous),
        (stable, current),
        (previous, validate(2, b=False, omit=True)),
    ]:
        assert recommend(first, second) == (initial, {})
    assert recommend(previous, current, ()) == (initial, {})

    def review(after):
        return review_adjustment(
            catalog,
            current,
            after,
            weakest_skill=1,
            old_weights=initial,
            adjusted_weights=adjusted,
            decline_tolerance=Fraction(1, 4),
        )

    assert review(validate(3)) == (adjusted, "kept")
    assert review(validate(3, b=False)) == (initial, "weak_skill_not_improved")
    assert review(validate(3, omit=True)) == (initial, "insufficient_evidence")


def test_full_toml_exercise():
    scenario = next(s for s in _RECIPE.scenarios if s.primary_skill == 23)
    scores = {
        case.id: exercise_evaluator(scenario.name, case.id, scenario.evaluator)["results"]
        for case in scenario.cases
    }
    report = exercise(_RECIPE, scores)
    assert json.loads(json.dumps(report)) == report
    assert [family["quota"] for family in report["families"].values()] == [
        3700,
        2500,
        4000,
        3100,
        2800,
        3100,
    ]
    assert len(report["skills"]) == 32
    assert len(report["cases"]) == 97
    assert len(report["cells"]) == 266
    assert all(row["quota"] == row["committed"] > 0 for row in report["cells"])
    assert {row["quota"] for row in report["cases"] if row["skill"] == 20} == {124}
    assert {row["quota"] for row in report["cells"] if row["skill"] == 20} == {62}
    assert report["totals"]["committed"] == 19_200
    assert report["totals"]["debt"] == 0
    recovery = report["recovery_and_supply"]
    assert recovery["released_after_interruption"] == 1
    assert recovery["released_lease_restored_steps"] == 8
    assert recovery["next_window_matches"]
    assert recovery["resumed_loss_steps"] == [8, 9, 10, 11]
    assert recovery["max_original_step_uses"] == 4
    assert recovery["counts"]["committed"] == 35
    assert recovery["counts"]["deduplicated"] == 11
    assert recovery["estimates"]["no_qualified_segments"]["status"] == "zero_qualification"
    adaptation = report["adaptation"]
    assert adaptation["all_meet_uses_initial"]
    assert adaptation["one_weak_round_uses_initial"]
    assert adaptation["insufficient_sources_uses_initial"]
    assert adaptation["unconfirmed_cause_uses_initial"]
    assert adaptation["skills"]["11"]["weight"] != adaptation["skills"]["11"]["initial_weight"]
    assert adaptation["gaps"] == {"11": "1"}
    assert (adaptation["exact_weight_total"], adaptation["rounded_total"]) == ("1", 19_200)
    assert Fraction(adaptation["min_multiplier"]) >= Fraction("0.8")
    assert adaptation["max_multiplier"] == "3/2"
    assert adaptation["no_improvement_review"]["restored_previous"]
    assert adaptation["regression_review"]["restored_previous"]
    assert adaptation["improvement_review"]["retained_adjustment"]
    isolation = report["source_isolation"]
    assert isolation["contrast"]["matched_repeats"] == 1
    assert isolation["contrast"]["independent_sources"] == 1
    assert isolation["training_then_validation_rejected"]
    assert isolation["validation_then_training_rejected"]
    assert isolation["recording_reassignment_after_restore_rejected"]
    assert isolation["sealed_to_training_rejected"]
    assert isolation["sealed_to_validation_rejected"]
    assert all(
        check["feedback_in_window"]
        and check["supervised_steps"]
        and check["feedback_outside_rejected"]
        and check["failed_score_rejected"]
        for check in report["skill_23_admission"]
    )
    assert len(report["skill_23_admission"]) == 3
    finite = report["finite_supply"]
    assert (finite["offered_steps"], finite["committed_steps"], finite["missing_steps"]) == (
        144,
        96,
        19_104,
    )
    assert finite["unused_qualified_steps"] == 48
    assert finite["rejected_segments"] == 3
    assert finite["rare"]["missing_steps"] == 50
    assert finite["unserved"]["committed"] == 0
    assert finite["unserved"]["debt"] == 66


def test_shared_source_assignments_are_frozen_and_survive_rounds(catalog):
    scheduler = QuotaScheduler(catalog, 40)
    cell, other = catalog.cells[:2]
    training = _window(cell, "first", range(3), source="old")
    scheduler.commit([scheduler.reserve(training).id])
    with pytest.raises(ValueError, match="not eligible for validation"):
        evaluate_validation(
            catalog,
            0,
            [ValidationObservation(1, "a", "old", True, recording="first")],
            min_sources_per_case=1,
        )
    held_out = _outcome(1, "a", "one", True)
    evaluate_validation(catalog, 0, [held_out], min_sources_per_case=1)
    with pytest.raises(ValueError, match="ownership changed"):
        reassigned = replace(held_out, source_group="two")
        evaluate_validation(catalog, 0, [held_out, reassigned], min_sources_per_case=2)
    with pytest.raises(ValueError, match="not eligible for train"):
        scheduler.reserve(_window(cell, held_out.recording, [0], source="one"))
    with pytest.raises(ValueError, match="not eligible for train"):
        scheduler.reserve(_window(cell, _validation_recording(1, "a", "test"), [0], source="test"))
    with pytest.raises(ValueError, match="ownership changed"):
        evaluate_validation(
            catalog,
            0,
            [ValidationObservation(1, "a", "one", True, recording="first")],
            min_sources_per_case=1,
        )
    with pytest.raises(ValueError, match="unknown recording"):
        scheduler.reserve(_window(cell, "unregistered", [0]))

    following = scheduler.next_round(40)
    pending = following.reserve(training)
    snapshot = json.loads(json.dumps(following.checkpoint()))
    restored = QuotaScheduler.restore(catalog, snapshot)
    assert restored.released_on_restore == 1
    following.release(pending.id)
    for ledger in (following, restored):
        ledger.release(ledger.reserve(training).id)
        with pytest.raises(ValueError, match="ownership changed"):
            ledger.reserve(_window(other, "first", [0], source="old"))
    corrupt_pending = json.loads(json.dumps(snapshot))
    corrupt_pending["pending"][0][1][0][-1] = other.layout
    with pytest.raises(ValueError, match="ownership changed"):
        QuotaScheduler.restore(catalog, corrupt_pending)

    purposes = dict(catalog.sources.purposes)
    recordings = dict(catalog.sources.recordings)
    frozen = SourceTable(purposes, recordings)
    purposes["one"] = "train"
    recordings["first"] = ("old", other)
    assert frozen.purposes["one"] == "validation"
    assert frozen.recordings["first"] == ("old", cell)
    with pytest.raises(TypeError):
        frozen.purposes["one"] = "train"  # ty: ignore[invalid-assignment]
    changed = QuotaCatalog(
        _recipe([(1, "first", ("left", "right"), ("a", "b")), (2, "second", ("left",), ("a",))]),
        sources=SourceTable(purposes, recordings),
    )
    with pytest.raises(ValueError, match="different source table"):
        QuotaScheduler.restore(changed, snapshot)


def test_contrast_counts_minimum_within_each_shared_source():
    a, b = Cell(1, "a", "left"), Cell(1, "b", "left")
    bindings = SourceTable(
        {"paired": "train", "a-only": "train", "b-only": "train", "sealed": "test"},
        {
            "one": ("paired", a),
            "two": ("paired", a),
            "three": ("paired", b),
            "four": ("a-only", a),
            "five": ("b-only", b),
            "sealed": ("sealed", a),
        },
    )
    counts = bindings.contrast_counts(
        [(1, "a"), (1, "b")],
        ["one", "two", "three", "four", "five", "three"],
        purpose="train",
    )
    assert counts["matched_repeats"] == 1
    assert counts["independent_sources"] == 1
    assert counts["unmatched_recordings"] == 3
    with pytest.raises(ValueError, match="not eligible for train"):
        bindings.contrast_counts([(1, "a"), (1, "b")], ["one", "sealed"], purpose="train")


def test_skill_23_score_ingress_requires_feedback_in_raw_window():
    cell = Cell(23, "chest", "left")
    example = exercise_evaluator("stop_after_no_effect", "chest", "attempt_stop_resume_v1")
    good, bad = (example["results"][result] for result in ("positive", "negative"))
    feedback = good["loss_feedback_tick"]
    final_tick = good["elapsed_steps"]
    raw_range = (0, final_tick + 1)
    source = "synthetic"
    scheduler = QuotaScheduler(
        QuotaCatalog(
            _recipe([(23, "stop_after_no_effect", ("left",), ("chest",))]),
            sources=SourceTable({source: "train"}, {"chest": (source, cell)}),
        ),
        10,
    )
    with pytest.raises(ValueError, match="feedback.*window"):
        window_from_score(
            cell,
            source,
            "chest",
            (feedback + 1, raw_range[1]),
            range(feedback + 1, raw_range[1]),
            good,
        )
    with pytest.raises(ValueError, match="failed score"):
        window_from_score(cell, source, "chest", raw_range, range(1, raw_range[1]), bad)
    with pytest.raises(ValueError, match="at least one effective target"):
        window_from_score(cell, source, "chest", raw_range, [feedback], good)
    window = window_from_score(cell, source, "chest", raw_range, range(1, raw_range[1]), good)
    assert window.window_range == raw_range
    assert window.feedback_tick == feedback
    assert window.loss_steps == tuple(range(good["loss_start_tick"], raw_range[1]))
    scheduler.commit([scheduler.reserve(window).id])
    state = json.loads(json.dumps(scheduler.checkpoint()))
    restored = QuotaScheduler.restore(scheduler.catalog, state)
    assert restored.report()["totals"]["committed"] == len(window.loss_steps)
    corrupt = state["commits"][0][0]
    corrupt[-1] = None
    with pytest.raises(ValueError, match="feedback"):
        QuotaScheduler.restore(scheduler.catalog, state)
    corrupt[-1] = window.loss_steps[0]
    with pytest.raises(ValueError, match="strictly after"):
        QuotaScheduler.restore(scheduler.catalog, state)
    corrupt[-1] = feedback
    corrupt[-2] = [feedback + 1, raw_range[1]]
    with pytest.raises(ValueError, match="feedback.*window"):
        QuotaScheduler.restore(scheduler.catalog, state)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("skill_uniform_fraction", 0.25),
        ("family_uniform_fraction", 0.75),
        ("max_target_uses_per_round", 1),
        ("adaptive_fraction", 0),
        ("max_share_multiplier", 2),
        ("consecutive_validation_rounds", 3),
    ],
)
def test_v1_rejects_config_that_disagrees_with_scheduler(field, bad_value):
    recipe = replace(_RECIPE, full=replace(_RECIPE.full, **{field: bad_value}))
    with pytest.raises(ValueError, match=field):
        exercise(recipe, {})

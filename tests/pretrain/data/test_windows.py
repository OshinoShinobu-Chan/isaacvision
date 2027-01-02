from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.data import windows
from isaacvision.pretrain.data.windows import Window, accounting, batches, rounds, slices
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule, validate_schedule

SETTINGS = load_config(DEFAULT_CONFIG).pretrain
RECIPE = load_recipe(SETTINGS.recipe)
PLAN = schedule(RECIPE, SETTINGS)


def _entries(lengths_by_scene=(53, 20, 71, 22)):
    steps = []
    for group in rounds(PLAN):
        lengths = dict(zip((t.key for t in group), lengths_by_scene, strict=True))
        data = {t.key: dict(steps=lengths[t.key], source=t.source, trace=t.key) for t in group}
        for rows in batches(group, lengths):
            steps.append(
                dict(
                    step=len(steps) + 1,
                    windows=[asdict(w) for w in rows],
                    targets=sum(map(len, rows)),
                    episodes=data,
                )
            )
    return steps


def test_order_coverage_and_carry_in_history():
    group = rounds(PLAN)[0]
    assert [PLAN["train"].index(t) for t in group] == [1, 6, 13, 18]
    entries = _entries()
    a, b = [Window(**w) for w in entries[0]["windows"][:2]]
    assert (a.start, a.stop, a.context) == (0, 16, 0)
    assert (b.start, b.stop, b.context) == (55, 71, 40)
    for start, step in enumerate(entries, 1):
        assert len(step["windows"]) == 8
        counted = accounting(PLAN, entries[:start])
        assert counted["next_cohort"] == start // 2
        assert counted["next_batch"] == start % 2
        assert counted["peak_uses"] <= 4
        if start % 2 == 0:
            assert counted["unique"] == start // 2 * 166
            assert all(not row["remaining"] for row in counted["episodes"].values())
    final = accounting(PLAN, entries)
    assert final["remaining"] == [] and final["sources"] == 11
    assert sum(a["committed"] for a in final["scenes"].values()) == final["targets"]
    shares = [row["mean_update_share"] for row in final["scenes"].values()]
    assert None not in shares
    assert sum(share for share in shares if share is not None) == pytest.approx(1)


def test_accounting_builds_both_batches_once_per_dispatched_cohort(monkeypatch):
    entries = _entries()
    planned = []

    def build(cohort, lengths):
        planned.append(cohort)
        return batches(cohort, lengths)

    monkeypatch.setattr(windows, "batches", build)
    accounting(PLAN, entries[:5])
    assert planned == list(rounds(PLAN)[:3])


def test_matching_cohort_windows_are_shared_but_replay_rebuilds_them(monkeypatch):
    groups = rounds(PLAN)
    entries = _entries()
    cache = {}
    calls = []
    original = windows.batches

    def build(cohort, actual_lengths):
        calls.append(cohort)
        return original(cohort, actual_lengths)

    monkeypatch.setattr(windows, "batches", build)
    for index in range(len(groups)):
        data = entries[2 * index]["episodes"]
        lengths = {key: row["steps"] for key, row in data.items()}
        pair = windows.cohort_windows(groups, index, lengths, cache)
        for batch in range(2):
            prefix = entries[: 2 * index + batch + 1]
            cursor = accounting(PLAN, prefix, cache)
            assert cursor["step"] == len(prefix)
            assert [asdict(w) for w in pair[batch]] == prefix[-1]["windows"]
    assert calls == list(groups)
    assert accounting(PLAN, entries) == cursor
    assert calls == 2 * list(groups)


def test_cohort_windows_are_not_reused_for_different_episode_lengths(monkeypatch):
    group = rounds(PLAN)[0]
    lengths = dict(zip((trial.key for trial in group), (53, 20, 71, 22), strict=True))
    cache = {}
    windows.cohort_windows(rounds(PLAN), 0, lengths, cache)
    entry = deepcopy(_entries()[0])
    key = group[0].key
    entry["episodes"][key]["steps"] += 1
    calls = []
    original = windows.batches

    def build(cohort, actual_lengths):
        calls.append(dict(actual_lengths))
        return original(cohort, actual_lengths)

    monkeypatch.setattr(windows, "batches", build)
    assert accounting(PLAN, [entry], cache)["step"] == 1
    assert calls == [{**lengths, key: lengths[key] + 1}]


def test_cohort_windows_are_not_reused_for_a_different_registered_plan(monkeypatch):
    group = rounds(PLAN)[0]
    lengths = dict(zip((trial.key for trial in group), (53, 20, 71, 22), strict=True))
    cache = {}
    windows.cohort_windows(rounds(PLAN), 0, lengths, cache)
    entry = _entries()[0]
    trials = list(PLAN["train"])
    trials[-1] = replace(trials[-1], seed=trials[-1].seed + 1)
    other_plan = {**PLAN, "train": tuple(trials)}
    calls = []
    original = windows.batches

    def build(cohort, actual_lengths):
        calls.append(tuple(trial.key for trial in cohort))
        return original(cohort, actual_lengths)

    monkeypatch.setattr(windows, "batches", build)
    assert accounting(other_plan, [entry], cache)["step"] == 1
    assert calls == [tuple(trial.key for trial in group)]


def test_accounting_audits_reuse_per_position_even_if_window_counts_agree(monkeypatch):
    # A repeated decision can belong to two otherwise distinct, individually legal windows.
    def overlapping(key, steps, *, reverse):
        for window in slices(key, steps, reverse=reverse):
            if steps == 19 and window.start == 16:
                yield Window(key, 15, 19)
            else:
                yield window

    monkeypatch.setattr(windows, "slices", overlapping)
    first, second = _entries((19, 8, 20, 10))[:2]
    usage = Counter(
        (w["key"], i)
        for entry in (first, second)
        for w in entry["windows"]
        for i in range(w["start"], w["stop"])
    )
    assert len(usage) == 57 and max(usage.values()) == 5
    with pytest.raises(ValueError, match="target reuse"):
        accounting(PLAN, [first, second])


@pytest.mark.parametrize("change", ["extra", "missing", "length", "approval", "source"])
def test_second_update_must_retain_the_entire_first_approval(change):
    first, second = [deepcopy(row) for row in _entries()[:2]]
    details = second["episodes"]
    key = next(iter(details))
    item = details[key]
    if change == "extra":
        details["unregistered"] = item
    elif change == "missing":
        del details[key]
    elif change == "length":
        item["steps"] = float(item["steps"])
    elif change == "approval":
        item["approval"] = "0" * 64
    else:
        item["source"] = "other"
    with pytest.raises(ValueError):
        accounting(PLAN, [first, second])


@pytest.mark.parametrize("length", [1, 11, 16, 32, 71, 96])
def test_windows_never_take_a_label_from_the_final_observation(length):
    for reverse in (False, True):
        chunks = list(slices("train.ac", length, reverse=reverse))
        assert Counter(i for w in chunks for i in range(w.start, w.stop)) == Counter(range(length))
        assert all(w.context <= w.start and 0 < len(w) <= 16 for w in chunks)


@pytest.mark.parametrize("bad", [-1, 0, 97, True, 1.0])
def test_accounting_rejects_invalid_episode_lengths_from_the_ledger(bad):
    first = deepcopy(_entries()[0])
    next(iter(first["episodes"].values()))["steps"] = bad
    with pytest.raises(ValueError, match="invalid episode length"):
        accounting(PLAN, [first])


def test_insufficient_capacity_or_duplicate_registration_never_shrinks_the_sample():
    group = rounds(PLAN)[0]
    with pytest.raises(ValueError, match="fit"):
        batches(group, {t.key: 96 for t in group})
    single = batches(group, {t.key: 1 for t in group})
    assert set(Counter(single[0] + single[1]).values()) == {4}
    with pytest.raises(ValueError, match="foreign or repeated trial"):
        validate_schedule(RECIPE, {**PLAN, "train": PLAN["train"][:-1] + (PLAN["train"][0],)})
    first = deepcopy(_entries()[0])
    first["windows"][0]["stop"] = first["windows"][0]["start"] + 17
    with pytest.raises(ValueError, match="changed window"):
        accounting(PLAN, [first])


def test_tampered_provenance_unfinished_batches_and_replayed_steps_are_not_commits():
    entries = _entries()
    clean = accounting(PLAN, entries[:2])
    assert clean["dispatched"] == 4
    for field, bad in (("step", 1), ("targets", 0), ("windows", [])):
        with pytest.raises(ValueError):
            accounting(PLAN, [entries[0], {**entries[1], field: bad}])
    altered = deepcopy(entries[1])
    next(iter(altered["episodes"].values()))["trace"] = "other"
    with pytest.raises(ValueError):
        accounting(PLAN, [entries[0], altered])
    assert accounting(PLAN, entries[:2]) == clean
    with pytest.raises(ValueError):
        accounting(PLAN, entries + entries[:1])

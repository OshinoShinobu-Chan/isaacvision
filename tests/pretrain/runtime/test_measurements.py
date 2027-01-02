"""Exercise stage accounting and actual activity overlap using simulated receipts."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest

from isaacvision.models.worldtoken.spec import RGB
from isaacvision.pretrain.data.windows import SCENES, accounting, batches, rounds
from isaacvision.pretrain.runtime.artifacts import digest, publish
from isaacvision.pretrain.runtime.measurements import rates, summarize

NS = 1_000_000_000


@dataclass
class _Trial:
    partition: str
    scenario: str
    case: str
    layout: str
    source: str
    setup: tuple = ()

    @property
    def key(self):
        return f"{self.partition}.{self.source}.{self.case}"

    def manifest(self):
        return asdict(self)


def _plan():
    groups = {
        p: [_Trial(p, name, name, "clear", f"{name}-{p}") for name in SCENES]
        for p in ("debug", "preview")
    }
    groups["train"] = [
        _Trial(
            "train",
            name,
            case,
            layout,
            f"{name}-{i}",
            setup=(4, 0) if layout == "moving_start" else (),
        )
        for i in range(6)
        for name, (case, layout) in zip(
            SCENES,
            (
                ("key", "detour"),
                ("gold", "clear"),
                ("drop_card", "moving_start"),
                ("fire", "clear"),
            ),
            strict=True,
        )
    ]
    return groups


def _rollout(run, trial, worker, start, pairs, begin, end, generation, *, boundary=False):
    key = trial.key
    policy = trial.partition == "preview"
    setup = len(trial.setup)
    info = dict(instance=worker["instance"], segment=f"{key}-{generation}")
    records = [dict(j=j, info=info, checked_ns=(start + 2 + j) * NS) for j in range(setup + 1)]
    opening = digest(dict(trial=trial.manifest(), records=records, allowed=[0]))
    decisions, delays = [], []
    width = (end - begin) * NS // max(pairs, 1)
    for i in range(pairs):
        first = begin * NS + i * width
        last = first + width if i + 1 < pairs else end * NS
        delay = 1000 * (i + 1)
        decisions.append(dict(source=setup + i, suggested=0, begin_ns=first, end_ns=first + delay))
        delays.append(delay)
        records.append(
            dict(
                j=setup + i + 1,
                info=dict(
                    info,
                    paired=True,
                    valid=True,
                    selected=0,
                    dispatched=0,
                    received=0,
                    selected_ns=first + delay,
                    dispatched_ns=first + delay,
                    response_ns=last - 1,
                ),
                checked_ns=last,
            )
        )
    edge = None
    if boundary:
        assert not pairs
        edge = dict(
            decision=dict(source=setup, suggested=0, begin_ns=begin * NS, end_ns=begin * NS + 1000),
            info=dict(
                info,
                paired=False,
                valid=False,
                selected=0,
                dispatched=0,
                selected_ns=begin * NS + 1000,
                dispatched_ns=begin * NS + 1000,
                response_ns=end * NS,
                ready_ns=(end + 8) * NS,
            ),
        )
        delays.append(1000)
    score = dict(
        steps=pairs,
        success=not boundary,
        reason="boundary_without_receipt" if boundary else "passed",
    )
    trace = dict(
        kind=worker["role"],
        trial=trial.manifest(),
        records=records,
        allowed=[0],
        goal_ready_ns=(begin - 1) * NS,
        decisions=decisions,
        score=score,
    )
    if policy:
        trace.update(boundary=edge, training_eligible=False)
    checksum = publish(run.directory / f"{key}.json", trace)
    times = dict(
        begin_ns=start * NS,
        prepare_ns=(start + 1) * NS,
        prepared_ns=(start + 5) * NS,
        released_ns=(start + 8) * NS,
        completed_ns=(end + 8) * NS,
        stored_ns=(end + 9) * NS,
    )
    counts: dict[str, object] = dict(
        preview=dict(
            index=worker["index"], generation=generation, draws=[{}], skipped=pairs, rejected=0
        )
    )
    if policy:
        stats = dict(
            first_ns=begin * NS,
            last_ns=end * NS,
            attempts=len(delays),
            paired=pairs,
            latency_ns=delays,
            stop=score["reason"],
        )
        counts.update(stats, cache_cleared=True)
        times["load_seconds"] = 0.25
    else:
        counts.update(frames=pairs + 1, write_ns=2 * NS)
    ledger = publish(
        run.directory / f"{key}.worker.json",
        dict(
            key=key,
            trace=checksum,
            opening=opening,
            worker=worker["local"],
            times=times,
            counts=counts,
        ),
    )
    common = dict(trace=checksum, worker=ledger, granted_ns=(start + 7) * NS)
    if policy:
        return dict(
            common,
            key=key,
            scope="preview",
            opening=opening,
            snapshot=2 * generation,
            score=score,
            training_eligible=False,
            verified_ns=(end + 10) * NS,
            diagnostics=stats,
        )
    approval = publish(
        run.directory / f"{key}.approval.json",
        dict(
            run=run.id,
            stage=run.stage,
            key=key,
            source=trial.source,
            trace=checksum,
            opening=opening,
            owner=worker["local"],
            generation=generation,
            instance=info["instance"],
            segment=info["segment"],
            training_eligible=trial.partition == "train",
        ),
    )
    return dict(
        common,
        source=trial.source,
        stage=run.stage,
        steps=pairs,
        approval=approval,
        review_ns=NS,
        verify_rgb_ns=NS,
        published_ns=(end + 10) * NS,
    )


def _cohort(run, group, start, workers, *, preview=None, preview_begin=13):
    keys = [t.key for t in group]
    details = {}
    for i, trial in enumerate(group):
        offset = 50 * (i // 2)
        details[trial.key] = _rollout(
            run,
            trial,
            workers[i % 2],
            start + offset,
            4,
            start + offset + 11 + i % 2,
            start + offset + 29,
            i + 1,
        )
    proof = None
    if preview is not None:
        trial = run.plan["preview"][preview - 1]
        proof = _rollout(
            run,
            trial,
            workers[-1],
            start,
            0,
            start + preview_begin,
            start + preview_begin + 10,
            preview,
            boundary=True,
        )
    callback_end = start + 39 if proof else None
    return (
        details,
        proof,
        dict(
            keys=keys,
            dispatch=[keys[:2], keys[2:]],
            started_ns=start * NS,
            granted_ns=(start + 7) * NS,
            ready_ns=(start + 90) * NS,
            train_end_ns=callback_end * NS if callback_end is not None else None,
            finished_ns=(start + 91) * NS,
            supply_wait_ns=(7 + (90 - (callback_end - start if callback_end else 7))) * NS,
            preview_wait_ns=NS if proof else 0,
            pool=dict(capacity=100, free=80, published=20, high_water=45),
        ),
    )


def _commit(run, step, details, windows, begin):
    window_rows = [asdict(w) for w in windows]
    targets = sum(map(len, windows))
    report = dict(
        step=step,
        optimizer_step=step,
        targets=targets,
        microbatches=[dict(windows=window_rows, targets=targets)],
        grad=1.0,
        change=0.25,
        delta_by_module=dict(vision=dict(nonzero=1, norm=0.25)),
        costs=dict(
            seconds=dict(adam=0.25),
            calls=dict(adam=1, backward=4, transfers=8),
            bytes=dict(
                h2d_rgb=100, h2d_small=10, metrics_d2h=20, device_before=30, target_rgb=1000
            ),
        ),
        begin_ns=begin * NS,
        compute_begin_ns=(begin + 1) * NS,
        compute_end_ns=(begin + 11) * NS,
        end_ns=(begin + 12) * NS,
    )
    return dict(
        step=step,
        stage=run.stage,
        episodes=details,
        targets=targets,
        windows=window_rows,
        plan="simulated",
        report=publish(run.directory / f"update-{step:02d}.json", report),
    )


def _evidence(tmp_path, stage="resume", *, live_cohorts=(2, 3, 4, 5)):
    plan = _plan()
    run = SimpleNamespace(
        id="0123456789abcdefabcd",
        stage=stage,
        directory=tmp_path / stage,
        plan=plan,
        start={"monotonic_ns": 0},
        settings=SimpleNamespace(producers=2),
    )
    run.directory.mkdir()
    workers = [
        dict(
            instance=f"instance{i}",
            index=i,
            local=i % 2,
            role="policy" if i == 2 else "teacher",
            display=f":{i}",
            save_id=f"{i:064x}",
            prefix=f"test-{i}",
            port=1000 + i,
        )
        for i in range(2 if stage == "pause" else 3)
    ]
    publish(run.directory / "workers.json", dict(workers=workers))

    commits, previews, timeline = [], [], []
    for i, group in enumerate(rounds(plan)):
        if i and stage == "pause":
            break
        start = 200 * (i + 1)
        if not i and stage == "resume":
            # Resume accounting has the pause prefix but cannot read pause files.
            details = {t.key: dict(source=t.source, steps=4, trace=digest(t.key)) for t in group}
        else:
            details, preview, times = _cohort(
                run,
                group,
                start,
                workers,
                preview=i - 1 if i >= 2 else None,
                preview_begin=13 if i in live_cohorts else 34,
            )
            if preview is not None:
                previews.append(preview)
            timeline.append(times)
        for j, windows in enumerate(batches(group, {t.key: 4 for t in group})):
            step = i * 2 + j + 1
            if not i and stage == "resume":
                commits.append(
                    dict(
                        step=step,
                        stage="pause",
                        episodes=details,
                        targets=sum(map(len, windows)),
                        windows=[asdict(w) for w in windows],
                        report="unavailable",
                        plan="unavailable",
                    )
                )
            else:
                concurrent = 0 < i < 5
                begin = start + (213 if concurrent else 100) + 13 * j
                commits.append(_commit(run, step, details, windows, begin))
    if stage != "pause":
        _, _, debug = _cohort(run, plan["debug"], 1400, workers)
        timeline.append(debug)
    return run, commits, previews, timeline


def test_resume_only_counts_new_commits_and_distinct_actual_intersections(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path)
    before = deepcopy((commits, previews, timeline))
    result = summarize(run, commits, previews, timeline)
    assert (commits, previews, timeline) == before
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    cumulative, prior = accounting(run.plan, commits), accounting(run.plan, commits[:2])
    assert result["unique"] == cumulative["unique"] - prior["unique"] == 80
    assert result["targets"] == cumulative["targets"] - prior["targets"] == 320
    assert result["updates"] == 10
    assert result["reuse"] == 4
    assert result["overlap_seconds"] == 4 * 12
    assert result["live_overlap_seconds"] == 4 * 9
    assert [r["step"] for r in result["timeline"]["live_overlap"]] == [3, 5, 7, 9]
    assert result["generation"]["attempts"] == 20
    assert result["generation"]["unique_steps"] == 80
    assert result["debug"]["steps"] == 16
    assert result["preview"]["attempts"] == result["preview"]["steps"] == 4
    assert result["preview"]["paired"] == 0
    assert result["latency"]["train_decision"] == dict(
        count=80,
        seconds=pytest.approx(0.0002),
        p50=0.000002,
        p95=0.000004,
        p99=0.000004,
    )
    assert result["latency"]["preview_inference"]["count"] == 4
    assert result["latency"]["supply_wait"]["seconds"] == 322
    assert result["latency"]["pre_grant"]["seconds"] == 35
    assert result["latency"]["post_training_supply_wait"]["seconds"] == 287
    assert result["latency"]["preview_tail_wait"]["seconds"] == 4
    assert result["costs"]["shared_pool_copy_calls"] == 24 * 5
    assert result["costs"]["explicit_transfer_bytes"]["learner_h2d"] == 1100
    assert result["costs"]["explicit_transfer_bytes"]["learner_d2h"] == 200
    assert result["costs"]["shared_pool_copy_bytes"] == 24 * 5 * RGB[0] * RGB[1] * RGB[2]
    assert result["costs"]["physical_bandwidth_bytes_per_second"] is None
    assert rates(result, 20) == dict(
        unique_per_second=4, targets_per_second=16, updates_per_second=0.5
    )


def test_pause_has_no_concurrency_gate_or_reference_update_count(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path, "pause")
    publish(run.directory / "reference-01.json", dict(step=1, targets=1000))
    result = summarize(run, commits, previews, timeline)
    assert (result["updates"], result["unique"], result["targets"]) == (2, 16, 64)
    assert result["overlap_seconds"] == result["live_overlap_seconds"] == 0
    assert result["debug"]["attempts"] == result["preview"]["attempts"] == 0


def test_one_four_way_interval_is_enough_in_an_uninterrupted_run(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path, "train", live_cohorts=(3,))
    result = summarize(run, commits, previews, timeline)
    assert (result["updates"], result["unique"], result["targets"]) == (12, 96, 384)
    assert result["live_overlap_seconds"] == 9
    assert [r["step"] for r in result["timeline"]["live_overlap"]] == [5]


def test_consistent_dispatch_keys_keep_the_registered_cohort_order(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path, "train", live_cohorts=(3,))
    result = summarize(run, commits, previews, timeline)

    assert [row["keys"] for row in result["timeline"]["cohorts"]] == [
        row["keys"] for row in timeline
    ]


def test_duplicate_dispatch_key_is_rejected_without_changing_legal_evidence(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path, "train", live_cohorts=(3,))
    timeline[0]["dispatch"][0].append(timeline[0]["dispatch"][0][0])

    with pytest.raises(ValueError, match="inconsistent dispatch timeline"):
        summarize(run, commits, previews, timeline)


def test_unchanged_clocks_without_live_activity_do_not_prove_overlap(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path, live_cohorts=())
    with pytest.raises(ValueError, match="no simultaneous"):
        summarize(run, commits, previews, timeline)


def test_policy_handoff_and_learner_audit_do_not_prove_overlap(tmp_path):
    run, commits, previews, timeline = _evidence(tmp_path)
    for item in commits[2:10:2]:
        path = run.directory / f"update-{item['step']:02d}.json"
        doc = json.loads(path.read_bytes())
        doc["compute_begin_ns"] = doc["end_ns"] - NS
        doc["compute_end_ns"] = doc["end_ns"]
        path.unlink()
        item["report"] = publish(path, doc)
    with pytest.raises(ValueError, match="no simultaneous"):
        summarize(run, commits, previews, timeline)


@pytest.mark.parametrize("change", ("duplicate", "stage", "digest", "no_delta", "foreign_approval"))
def test_rejects_uncommitted_or_foreign_evidence(tmp_path, change):
    run, commits, previews, timeline = _evidence(tmp_path)
    if change == "duplicate":
        commits[3] = commits[2]
    elif change == "stage":
        commits[2]["stage"] = "pause"
    elif change == "digest":
        commits[2]["report"] = commits[3]["report"]
    elif change == "no_delta":
        path = run.directory / "update-03.json"
        doc = json.loads(path.read_bytes())
        doc["change"] = 0
        path.unlink()
        commits[2]["report"] = publish(path, doc)
    else:
        run.id = "different"
    with pytest.raises(ValueError, match="order|commits|hash|optimizer update|unapproved"):
        summarize(run, commits, previews, timeline)


@pytest.mark.parametrize(
    ("field", "impostor"),
    (("owner", False), ("owner", 0.0), ("generation", True), ("generation", 1.0)),
)
def test_rejects_noninteger_approval_identifier(tmp_path, field, impostor):
    run, commits, previews, timeline = _evidence(tmp_path, "pause")
    key = next(iter(commits[0]["episodes"]))
    path = run.directory / f"{key}.approval.json"
    approval = json.loads(path.read_bytes())
    assert approval[field] == impostor
    approval[field] = impostor
    path.unlink()
    checksum = publish(path, approval)
    for commit in commits:
        commit["episodes"][key]["approval"] = checksum

    with pytest.raises(ValueError, match="unapproved teacher evidence"):
        summarize(run, commits, previews, timeline)


@pytest.mark.parametrize("seconds", (0, -1, True, float("inf"), float("nan")))
def test_rates_requires_a_positive_finite_sealed_denominator(seconds):
    with pytest.raises(ValueError, match="sealed"):
        rates({}, seconds)

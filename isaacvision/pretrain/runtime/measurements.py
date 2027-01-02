"""Reconcile completed production receipts and measure their actual concurrent work."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from itertools import pairwise
from math import ceil, isfinite, prod

from isaacvision.models.worldtoken.spec import RGB

from ..data.windows import UPDATES, accounting, roster
from .artifacts import NO_DIGEST, canonical, digest, read_json
from .processes import check_roster

_NS = 1_000_000_000


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _clocks(*marks: int) -> None:
    _require(
        all(type(t) is int and t >= 0 for t in marks) and list(marks) == sorted(marks),
        "inconsistent monotonic evidence clocks",
    )


def _nonnegative(value):
    return type(value) in (int, float) and value >= 0 and isfinite(value)


def _distribution(values):
    ordered = sorted(values)
    size = len(ordered)
    return dict(
        count=size,
        seconds=sum(ordered),
        **{f"p{p}": ordered[ceil(p * size / 100) - 1] if size else None for p in (50, 95, 99)},
    )


def _seconds(spans):
    return sum(row["end_ns"] - row["begin_ns"] for row in spans) / _NS


def _workers(run):
    rows = read_json(run.directory / "workers.json")["workers"]
    roles = ["teacher"] * run.settings.producers + ([] if run.stage == "pause" else ["policy"])
    check_roster(rows, len(roles))
    local = list(range(run.settings.producers)) + ([] if run.stage == "pause" else [0])
    _require(
        [row["role"] for row in rows] == roles
        and canonical([row["local"] for row in rows]) == canonical(local),
        "incorrect production roles or local worker indices",
    )
    return {row["instance"]: row for row in rows}


def _turns(trace: dict, setup: int) -> tuple[int, int, list[int], list[float]]:
    """Use the checked final draw, or the boundary response before release and handoff."""
    records, decisions = trace["records"], trace["decisions"]
    boundary = trace.get("boundary")
    _require(
        len(records) == setup + len(decisions) + 1 and (decisions or boundary),
        "incomplete rollout evidence",
    )
    turns = [
        (decision, before, after["info"], after["checked_ns"])
        for decision, (before, after) in zip(decisions, pairwise(records[setup:]), strict=True)
    ]
    if boundary is not None:
        info = boundary["info"]
        turns.append((boundary["decision"], records[-1], info, info["response_ns"]))

    first = turns[0][0]["begin_ns"]
    delays, receipts = [], []
    for decision, before, info, checked in turns:
        begin, end = decision["begin_ns"], decision["end_ns"]
        origin = before["info"]
        paired = boundary is None or info is not boundary["info"]
        _require(
            decision["source"] == before["j"]
            and all(info[k] == origin[k] for k in ("instance", "segment"))
            and all(info[k] == decision["suggested"] for k in ("selected", "dispatched"))
            and info["paired"] is paired
            and info["valid"] is paired
            and (not paired or info["received"] == decision["suggested"]),
            "rollout decision lacks its matching receipt",
        )
        _clocks(
            before["checked_ns"],
            begin,
            end,
            info["selected_ns"],
            info["dispatched_ns"],
            info["response_ns"],
            checked,
        )
        delays.append(end - begin)
        receipts.append((info["response_ns"] - info["dispatched_ns"]) / _NS)
    _require(turns[-1][-1] > first, "empty rollout operation interval")
    return first, turns[-1][-1], delays, receipts


def _rollout(run, trial, workers, detail, proof):
    key, setup = trial.key, len(trial.setup)
    policy = trial.partition == "preview"
    evidence = proof if policy else detail
    ledger = read_json(
        run.directory / f"{key}.worker.json",
        expected=evidence["worker"] if evidence is not None else NO_DIGEST,
    )
    trace = read_json(run.directory / f"{key}.json", expected=ledger["trace"])
    record = trace["records"][0]["info"]
    worker = workers.get(record["instance"])
    opening = dict(
        trial=trace["trial"], records=trace["records"][: setup + 1], allowed=trace["allowed"]
    )
    _require(
        ledger["key"] == key
        and worker is not None
        and worker["role"] == trace["kind"] == ("policy" if policy else "teacher")
        and ledger["worker"] == worker["local"]
        and digest(trace["trial"]) == digest(trial.manifest())
        and digest(opening) == ledger["opening"]
        and (evidence is None or ledger["trace"] == evidence["trace"]),
        "foreign rollout evidence",
    )
    times, counts = ledger["times"], ledger["counts"]
    preview = counts["preview"]
    first, last, delays, receipts = _turns(trace, setup)
    paired = len(trace["decisions"])
    score = trace["score"]
    _require(
        type(score["steps"]) is int
        and score["steps"] == paired
        and type(score["success"]) is bool
        and preview["index"] == worker["index"],
        "inconsistent rollout counts or preview lane",
    )
    row = dict(
        key=key,
        partition=trial.partition,
        source=trial.source,
        trace=ledger["trace"],
        worker=worker["index"],
        instance=record["instance"],
        begin_ns=first,
        end_ns=last,
        times=times,
        attempts=len(delays),
        paired=paired,
        setup=setup,
        preview=dict(
            published=len(preview["draws"]),
            skipped=preview["skipped"],
            rejected=preview["rejected"],
        ),
    )
    _clocks(
        run.start["monotonic_ns"],
        times["begin_ns"],
        times["prepare_ns"],
        opening["records"][-1]["checked_ns"],
        times["prepared_ns"],
        times["released_ns"],
        trace["goal_ready_ns"],
        first,
        last,
        times["completed_ns"],
        times["stored_ns"],
    )
    samples = dict(
        preparation=[(times["prepared_ns"] - times["prepare_ns"]) / _NS],
        authorization=[(times["released_ns"] - times["prepared_ns"]) / _NS],
        operation=[(last - first) / _NS],
        receipt=receipts,
    )
    if policy:
        stats = proof["diagnostics"]
        _require(
            trace["training_eligible"] is False
            and counts["cache_cleared"] is True
            and proof["opening"] == ledger["opening"]
            and proof["score"] == score
            and (stats["first_ns"], stats["last_ns"], stats["attempts"], stats["paired"])
            == (first, last, len(delays), paired)
            and stats["latency_ns"] == delays
            and all(counts[k] == v for k, v in stats.items())
            and _nonnegative(times["load_seconds"]),
            "inconsistent independent policy evidence",
        )
        _clocks(times["prepared_ns"], proof["granted_ns"], times["released_ns"])
        _clocks(times["stored_ns"], proof["verified_ns"])
        row.update(
            snapshot=proof["snapshot"],
            granted_ns=proof["granted_ns"],
            verified_ns=proof["verified_ns"],
            success=score["success"],
            reason=score["reason"],
        )
        samples.update(inference=[d / _NS for d in delays], actor_load=[times["load_seconds"]])
    else:
        approval = read_json(
            run.directory / f"{key}.approval.json",
            expected=detail["approval"] if detail is not None else NO_DIGEST,
        )
        _require(
            (approval["run"], approval["stage"], approval["key"], approval["source"])
            == (run.id, run.stage, key, trial.source)
            and type(approval["owner"]) is int
            and (approval["trace"], approval["opening"], approval["owner"])
            == (ledger["trace"], ledger["opening"], worker["local"])
            and (approval["instance"], approval["segment"])
            == (record["instance"], record["segment"])
            and approval["training_eligible"] is (trial.partition == "train")
            and type(approval["generation"]) is int
            and preview["generation"] == approval["generation"]
            and score["success"]
            and trace.get("boundary") is None
            and counts["frames"] == paired + 1
            and _nonnegative(counts["write_ns"]),
            "unapproved teacher evidence",
        )
        row["written_frames"] = counts["frames"]
        samples.update(decision=[d / _NS for d in delays], pool_write=[counts["write_ns"] / _NS])
        if detail is not None:
            _require(
                detail["steps"] == paired,
                "inconsistent committed teacher evidence",
            )
            _clocks(times["prepared_ns"], detail["granted_ns"], times["released_ns"])
            _clocks(times["stored_ns"], detail["published_ns"])
            row.update(granted_ns=detail["granted_ns"], published_ns=detail["published_ns"])
            samples.update(
                review=[detail["review_ns"] / _NS], verify_rgb=[detail["verify_rgb_ns"] / _NS]
            )
    return row, samples


def _updates(run, commits, ready):
    reports, spans = [], []
    end = run.start["monotonic_ns"]
    for item in commits:
        step = item["step"]
        report = read_json(run.directory / f"update-{step:02d}.json", expected=item["report"])
        windows = [w for batch in report["microbatches"] for w in batch["windows"]]
        begin, stop = report["compute_begin_ns"], report["compute_end_ns"]
        costs = report["costs"]
        _clocks(end, report["begin_ns"], begin, stop, report["end_ns"])
        _require(
            begin < stop
            and all(ready[w["key"]] <= report["begin_ns"] for w in windows)
            and report["step"] == report["optimizer_step"] == step
            and report["targets"]
            == item["targets"]
            == sum(b["targets"] for b in report["microbatches"])
            and digest(windows) == digest(item["windows"])
            and _nonnegative(report["grad"])
            and report["grad"] > 0
            and _nonnegative(report["change"])
            and report["change"] > 0
            and any(
                part["nonzero"] > 0 and _nonnegative(part["norm"]) and part["norm"] > 0
                for part in report["delta_by_module"].values()
            )
            and costs["calls"]["adam"] == 1
            and costs["calls"]["backward"] > 0
            and all(
                _nonnegative(v)
                for group in ("seconds", "calls", "bytes")
                for v in costs[group].values()
            ),
            "unverified optimizer update",
        )
        end = report["end_ns"]
        spans.append(
            dict(
                step=step,
                begin_ns=begin,
                end_ns=stop,
                update_begin_ns=report["begin_ns"],
                update_end_ns=end,
            )
        )
        reports.append(costs)
    return spans, reports


def _cohorts(run, timeline, training, debug, teachers, policies):
    row_keys = [set(row["keys"]) for row in timeline]
    _require(
        row_keys == training + ([debug] if debug else []),
        "different production timeline and committed cohorts",
    )
    ready, waits = {}, defaultdict(list)
    previous = run.start["monotonic_ns"]
    assigned = set()
    for row, expected_keys in zip(timeline, row_keys, strict=True):
        start, grant, done, end = (
            row[k] for k in ("started_ns", "granted_ns", "ready_ns", "finished_ns")
        )
        train_end = row["train_end_ns"]
        _clocks(previous, start, grant, done, end)
        if train_end is not None:
            _clocks(grant, train_end, end)
        lanes = [key for wave in row["dispatch"] for key in wave]
        lane_keys = set(lanes)
        _require(
            len(lanes) == len(row["keys"]) == len(lane_keys) and lane_keys == expected_keys,
            "inconsistent dispatch timeline",
        )
        wave_start = start
        for wave in row["dispatch"]:
            _require(bool(wave), "empty production wave")
            for index, key in enumerate(wave):
                item = teachers[key]
                times = item["times"]
                _clocks(
                    wave_start,
                    times["begin_ns"],
                    times["stored_ns"],
                    item.get("published_ns", done),
                    done,
                )
                _require(item["worker"] == index, "different producer assignment")
                ready[key] = done
            wave_start = max(
                teachers[key].get("published_ns", teachers[key]["times"]["stored_ns"])
                for key in wave
            )
        for key in row["dispatch"][0]:
            if "granted_ns" in teachers[key]:
                _clocks(teachers[key]["granted_ns"], grant)
        active = [p for p in policies if start <= p["times"]["begin_ns"] < end]
        _require(len(active) <= 1, "multiple policy actors in one production cohort")
        if active:
            policy = active[0]
            _clocks(policy["granted_ns"], grant)
            _clocks(policy["verified_ns"], end)
            _require(
                train_end is not None and lane_keys != debug,
                "policy outside concurrent production",
            )
            assigned.add(policy["key"])
        if expected_keys != debug:
            supply = row["supply_wait_ns"]
            waits["supply_wait"].append(supply / _NS)
            waits["pre_grant"].append((grant - start) / _NS)
            waits["post_training_supply_wait"].append((supply - (grant - start)) / _NS)
            waits["preview_tail_wait"].append(row["preview_wait_ns"] / _NS)
            waits["collection"].append((done - start) / _NS)
        previous = end
    _require(
        assigned == {p["key"] for p in policies}, "policy operation outside production timeline"
    )
    return ready, waits


def _callback_clocks(timeline, updates):
    """Correlate same-cohort timestamps with the actual training callback."""
    for row in timeline:
        inside = [
            r
            for r in updates
            if r["update_begin_ns"] < row["finished_ns"] and row["started_ns"] < r["update_end_ns"]
        ]
        train_end = row["train_end_ns"]
        _require(len(inside) == (2 if train_end is not None else 0), "incorrect training callback")
        if inside:
            _clocks(
                row["granted_ns"],
                inside[0]["update_begin_ns"],
                inside[-1]["update_end_ns"],
                train_end,
            )


def _overlap(updates, teachers, policies):
    all_spans = [
        (name, row)
        for name, spans in (("update", updates), ("teacher", teachers), ("preview", policies))
        for row in spans
    ]
    boundaries = sorted({row[k] for _, row in all_spans for k in ("begin_ns", "end_ns")})
    overlaps, live = [], []
    for begin, end in pairwise(boundaries):
        active = defaultdict(list)
        for role, row in all_spans:
            if row["begin_ns"] <= begin and end <= row["end_ns"]:
                active[role].append(row)
        if active["update"] and active["teacher"]:
            part = dict(
                begin_ns=begin,
                end_ns=end,
                step=active["update"][0]["step"],
                teachers=[r["key"] for r in active["teacher"]],
                preview=active["preview"][0]["key"] if active["preview"] else None,
            )
            overlaps.append(part)
            if len({r["worker"] for r in active["teacher"]}) >= 2 and active["preview"]:
                live.append(part)
    return overlaps, live


def _attempts(rows):
    return dict(
        attempts=len(rows),
        steps=sum(r["attempts"] for r in rows),
        paired=sum(r["paired"] for r in rows),
        setup_steps=sum(r["setup"] for r in rows),
        sources=len({r["source"] for r in rows}),
    )


def _costs(reports, teachers, policies, samples):
    meter = {group: Counter() for group in ("seconds", "calls", "bytes")}
    for report in reports:
        for group, counts in meter.items():
            counts.update(report[group])
        for key, seconds in report["seconds"].items():
            samples[f"learner_{key}_per_update"].append(seconds)
    byte_counts = meter["bytes"]
    streams = [r["preview"] for r in (*teachers, *policies)]
    written_frames = sum(r["written_frames"] for r in teachers)
    h2d = [v for k, v in byte_counts.items() if k.startswith("h2d_")]
    d2h = [v for k, v in byte_counts.items() if k.endswith("_d2h")]
    return dict(
        learner={k: dict(v) for k, v in meter.items()},
        shared_pool_copy_bytes=written_frames * prod(RGB),
        shared_pool_copy_calls=written_frames,
        explicit_transfer_bytes=dict(
            learner_h2d=sum(h2d) if h2d else None,
            learner_d2h=sum(d2h) if d2h else None,
            learner_device_copy=byte_counts.get("device_before"),
            preview_h2d=None,
            preview_d2h=None,
        ),
        physical_bandwidth_bytes_per_second=None,
        page_migration_bytes=None,
        preview_draws={
            k: sum(row[k] for row in streams) for k in ("published", "skipped", "rejected")
        },
    )


def summarize(run, commits, previews, timeline):
    """Return stage-local measurements from complete, previously admitted receipts.

    The run supplies the registered plan, identity, stage clock and output
    directory. Commits include the sealed pause prefix on resume; only current
    stage evidence is read. A passing train/resume needs a positive four-way
    intersection. The result has no start-to-finish throughput denominator.
    """
    stage = run.stage
    prefix = 2 if stage == "resume" else 0
    _require(
        len(commits) == (2 if stage == "pause" else UPDATES)
        and [row["stage"] for row in commits]
        == ["pause"] * prefix + [stage] * (len(commits) - prefix),
        "missing or foreign production commits",
    )
    cumulative = accounting(run.plan, commits)
    current = commits[prefix:]
    cohorts = [item["episodes"] for item in current[::2]]
    details = {k: v for cohort in cohorts for k, v in cohort.items()}
    tasks = roster(run.plan, stage)
    expected_preview = [] if stage == "pause" else [t.key for t in run.plan["preview"]]
    _require(
        [p["key"] for p in previews] == expected_preview
        and [p["snapshot"] for p in previews] == list(range(2, 2 * len(previews) + 1, 2)),
        "missing or mismatched preview snapshots",
    )
    workers = _workers(run)
    teachers, policies, samples = {}, [], defaultdict(list)
    proofs = {p["key"]: p for p in previews}
    for key, trial in tasks.items():
        row, timings = _rollout(run, trial, workers, details.get(key), proofs.get(key))
        if trial.partition == "preview":
            policies.append(row)
            scope = "preview"
        else:
            teachers[key] = row
            scope = trial.partition
        for name, values in timings.items():
            samples[f"{scope}_{name}"].extend(values)
    teacher_rows = list(teachers.values())
    participants = [*teacher_rows, *policies]
    for worker in workers.values():
        turns = sorted(
            (r["times"] for r in participants if r["worker"] == worker["index"]),
            key=lambda t: t["begin_ns"],
        )
        for before, after in pairwise(turns):
            _clocks(before["stored_ns"], after["begin_ns"])
    debug = {k for k, row in teachers.items() if row["partition"] == "debug"}
    ready, waits = _cohorts(
        run, timeline, [set(group) for group in cohorts], debug, teachers, policies
    )
    updates, reports = _updates(run, current, ready)
    _callback_clocks(timeline, updates)
    if debug:
        _clocks(updates[-1]["update_end_ns"], timeline[-1]["started_ns"])
    ends = {row["step"]: row["update_end_ns"] for row in updates}
    for policy in policies:
        if policy["snapshot"] in ends:
            _clocks(ends[policy["snapshot"]], policy["times"]["begin_ns"])
    training = [row for key, row in teachers.items() if key not in debug]
    overlaps, live = _overlap(updates, training, policies)
    _require(
        stage == "pause" or live, "no simultaneous learner, two teachers and independent policy"
    )
    for name, values in waits.items():
        samples[name].extend(values)
    samples["update"] = [(r["update_end_ns"] - r["update_begin_ns"]) / _NS for r in updates]
    samples["learner_compute"] = [(r["end_ns"] - r["begin_ns"]) / _NS for r in updates]
    costs = _costs(reports, teacher_rows, policies, samples)
    stage_counts = [cumulative["episodes"][key] for key in details]
    unique = sum(row["unique"] for row in stage_counts)
    targets = sum(row["committed"] for row in stage_counts)
    return dict(
        run=run.id,
        stage=stage,
        unique=unique,
        targets=targets,
        updates=len(updates),
        reuse=targets / unique,
        overlap_seconds=_seconds(overlaps),
        live_overlap_seconds=_seconds(live),
        timeline=dict(
            updates=updates,
            teachers=teacher_rows,
            previews=policies,
            cohorts=deepcopy(timeline),
            overlap=overlaps,
            live_overlap=live,
        ),
        generation=dict(
            **_attempts(training),
            qualified_attempts=len(training),
            unique_steps=sum(r["paired"] for r in training),
            rejection_reasons={},
            collection_seconds=sum(waits["collection"]),
        ),
        debug=_attempts([teachers[key] for key in debug]),
        preview=dict(
            **_attempts(policies),
            failures=dict(Counter(r["reason"] for r in policies if not r["success"])),
        ),
        backpressure=dict(
            reservation="fail_fast",
            pool_high_water=max(r["pool"]["high_water"] for r in timeline),
            full_snapshots=sum(r["pool"]["free"] == 0 for r in timeline),
        ),
        latency={name: _distribution(values) for name, values in samples.items()},
        costs=costs,
    )


def rates(measurements: Mapping[str, int], seconds: float) -> dict[str, float]:
    """Convert stage counters using the externally sealed stage wall clock."""
    _require(_nonnegative(seconds) and seconds > 0, "expected positive sealed wall seconds")
    return {
        f"{key}_per_second": measurements[key] / seconds for key in ("unique", "targets", "updates")
    }

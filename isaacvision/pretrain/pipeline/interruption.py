"""Reconstruct the confirmed lower bound on interactions after an interrupted stage."""

import re
from dataclasses import dataclass
from typing import NotRequired, TypedDict

from ..data.windows import roster
from ..runtime.artifacts import NO_DIGEST, canonical, digest, read_json

_BAD_EVIDENCE = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    OverflowError,
    RecursionError,
)


class _JournalEntry(TypedDict):
    info: object
    decision: object
    terminated: NotRequired[object]
    truncated: NotRequired[object]


class _EvidenceCount(TypedDict):
    confirmed_steps: int
    evidence: dict[str, str]


class _EvidenceConflict(TypedDict):
    trajectory: _EvidenceCount
    journal: _EvidenceCount


class _PendingEvidence(TypedDict):
    confirmed_steps: int
    reserved_steps: int
    unconfirmed_steps_upper_bound: int
    evidence: dict[str, str] | None
    evidence_conflict: NotRequired[_EvidenceConflict]
    unverified_result: NotRequired[bool]


@dataclass(frozen=True, slots=True)
class _VerifiedReceipt:
    identity: str
    successor: tuple[str, int] | None = None


@dataclass(frozen=True, slots=True)
class _VerifiedEvidence:
    screen_opening: str | None
    receipts: list[_VerifiedReceipt]
    binding: dict[str, str]
    conflicting_draw: bool = False


def _screen_origin(matches, trial, key, number, teachers, manifest):
    from ..scenario.live import match

    side = int(key.rsplit(".", 1)[1])
    worker = matches["workers"][side]
    pairs = matches["pairs"]
    if number < len(pairs):
        pair = pairs[number]
        claim = pair["sides"][side]
        if pair["key"] != trial.key or claim["teacher"] not in teachers:
            raise ValueError("foreign screen pair")
        return worker, claim["teacher"], claim["sha256"], None
    item = matches["pending"]
    names, openings = item["started"], item["openings"]
    if (
        number != len(pairs)
        or canonical(item["trial"]) != manifest
        or item["matched"] is not True
        or not side < len(names) <= 2
        or len(openings) != 2
    ):
        raise ValueError("screen side was not released from a matched opening")
    for opening, expected in zip(openings, matches["workers"], strict=True):
        proof = opening["evidence"]
        if (
            opening["trial"] != trial.key
            or opening["group"] != openings[0]["group"]
            or proof["run"] != number + 2
            or any(proof[k] != expected[k] for k in ("instance", "save_id"))
        ):
            raise ValueError("foreign matched opening")
    match(openings[0]["summary"], openings[1]["summary"])
    if names[side] not in teachers:
        raise ValueError("unregistered screen actor")
    return worker, names[side], NO_DIGEST, openings[side]


def _receipt(
    before: dict, info: dict, decision: object, index: int, allowed: list[int], released: int
) -> str | None:
    """Confirm a native action independently of visual or scoring checks."""
    from isaacvision.gym.bridge.protocol import recorded_frame

    from ..evaluation.replay import check_proposal
    from ..evaluation.review import boundary_reason
    from ..scenario.identity import check_receipt

    key, end = check_proposal(decision, before, released)
    if (
        key not in allowed
        or type(before["j"]) is not int
        or before["j"] != index
        or not re.fullmatch("[0-9a-f]{32}", before["rgb"])
        or type(before["checked_ns"]) is not int
        or before["checked_ns"] < before["info"]["ready_ns"]
    ):
        raise ValueError("action does not belong to the released chronology")
    if info["terminated"] is True or "transition" in info:
        return boundary_reason(before, info, key, end)
    recorded_frame(info["state"])
    ready = info["ready_ns"]
    if type(ready) is not int:
        raise ValueError("invalid native receipt clock")
    check_receipt(before["info"], info, key, window=(end, ready))
    return None


def _receipt_id(before: dict, info: dict) -> str:
    # The source draw is bound by the proposal. The receipt can be valid without a
    # following checked draw, or without any scoring or policy diagnostics.
    return digest((before["rgb"], before["checked_ns"], info))


def _checked_successor(row: dict, index: int) -> tuple[str, int] | None:
    rgb, checked = row.get("rgb"), row.get("checked_ns")
    if (
        type(row.get("j")) is int
        and row["j"] == index
        and type(rgb) is str
        and re.fullmatch("[0-9a-f]{32}", rgb)
        and type(checked) is int
        and checked >= row["info"]["ready_ns"]
    ):
        return rgb, checked
    return None


def _journal_receipts(
    records, journal: list[_JournalEntry], offset: int, allowed, released: int, limit: int
) -> tuple[list[_VerifiedReceipt], bool]:
    if type(journal) is not list or len(journal) > limit:
        raise ValueError("invalid action journal length")
    confirmed = []
    for index, entry in enumerate(journal, offset):
        try:
            info = entry["info"]
            if (
                not isinstance(info, dict)
                or entry["terminated"] is not info["terminated"]
                or entry["truncated"] is not info["truncated"]
            ):
                break
            before = records[index]
            boundary = _receipt(before, info, entry["decision"], index, allowed, released)
            successor = None
            if not boundary and index + 1 < len(records):
                after = records[index + 1]
                if canonical(after["info"]) != canonical(info):
                    return confirmed, True
                successor = _checked_successor(after, index + 1)
            confirmed.append(_VerifiedReceipt(_receipt_id(before, info), successor))
        except _BAD_EVIDENCE:
            break
        if boundary:
            break
    return confirmed, False


def _trajectory_receipts(
    run, trace, offset, branch, summary, allowed, released, role
) -> list[_VerifiedReceipt]:
    from ..evaluation.replay import task_rows

    if (
        trace["kind"] != role
        or canonical(trace["allowed"]) != canonical(allowed)
        or canonical(trace["summary"]) != canonical(summary)
    ):
        raise ValueError("foreign trajectory")
    rows = task_rows(run.config, branch, trace, offset)
    decisions = trace["decisions"]
    boundary = trace["boundary"] if role == "policy" else None
    released = max(released, trace["goal_ready_ns"])
    confirmed = []
    for i, decision in enumerate(decisions):
        before, after = rows[i], rows[i + 1]
        info = after["info"]
        index = offset + i
        if _receipt(before, info, decision, index, allowed, released) is not None:
            raise ValueError("native boundary in ordinary trajectory decisions")
        confirmed.append(
            _VerifiedReceipt(_receipt_id(before, info), _checked_successor(after, index + 1))
        )
    if role == "policy":
        reason = "limit"
        if boundary is not None:
            reason = _receipt(
                rows[-1],
                boundary["info"],
                boundary["decision"],
                offset + len(decisions),
                allowed,
                released,
            )
            confirmed.append(_VerifiedReceipt(_receipt_id(rows[-1], boundary["info"])))
        if reason is None or reason != trace["stop"]:
            raise ValueError("unverified trajectory end")
    return confirmed


def _reconcile(
    trajectory: _VerifiedEvidence | None,
    journal: _VerifiedEvidence | None,
    reserved: int,
    limit: int,
) -> _PendingEvidence:
    if trajectory is not None and journal is not None:
        common = 0
        if trajectory.screen_opening == journal.screen_opening:
            shared = min(len(trajectory.receipts), len(journal.receipts))
            pairs = zip(trajectory.receipts, journal.receipts, strict=False)
            for step, (left, right) in enumerate(pairs, 1):
                if left.identity != right.identity:
                    break
                # Intermediate draws bind the next action. A final checked draw
                # has no next pair, so compare it here when both copies have it.
                if (
                    step == shared
                    and left.successor is not None
                    and right.successor is not None
                    and left.successor != right.successor
                ):
                    break
                common += 1
        # An interrupted prefix can agree with a longer trajectory; an internally
        # contradictory successor is evidence of disagreement, even at step one.
        if common < len(journal.receipts) or journal.conflicting_draw:
            return dict(
                confirmed_steps=common,
                reserved_steps=reserved,
                unconfirmed_steps_upper_bound=limit - common,
                evidence=None,
                evidence_conflict=dict(
                    trajectory=dict(
                        confirmed_steps=len(trajectory.receipts), evidence=trajectory.binding
                    ),
                    journal=dict(confirmed_steps=len(journal.receipts), evidence=journal.binding),
                ),
            )
    chosen = trajectory or journal
    steps = len(chosen.receipts) if chosen else 0
    return dict(
        confirmed_steps=steps,
        reserved_steps=reserved,
        unconfirmed_steps_upper_bound=0 if trajectory is not None else limit - steps,
        evidence=chosen.binding if chosen and steps else None,
    )


def _recover_attempt(
    run, metadata, trial, key: str, released: int, task_count: int, results: dict[str, str | None]
) -> _PendingEvidence:
    from ..scenario.permissions import permissions
    from .session import verify_opening

    branch = trial.binding(run.recipe)[1]
    allowed = list(permissions(branch.actions))
    limit = branch.max_steps
    manifest = trial.manifest()
    manifest_bytes = canonical(manifest)
    screen = run.stage == "screen"
    role = "policy" if trial.partition in ("policy", "preview") else "teacher"
    prefix_length = 1 + len(trial.setup)
    if screen:
        number = run.plan["screen"].index(trial)
        worker, teacher, receipt, matched = _screen_origin(
            metadata, trial, key, number, branch.teachers, manifest_bytes
        )
        base = f"{number:02d}-{worker['index']}"
    else:
        base = key
        teacher, receipt, matched = None, NO_DIGEST, None
        opening = read_json(run.directory / f"{key}.opening.json", private=True)
        opening_bytes = canonical(opening)
        initial = opening["records"][0]["info"]
        (worker,) = (
            w
            for w in metadata["workers"]
            if w["role"] == role and w["instance"] == initial["instance"]
        )
        number = initial["admission"]["run"] - 2
        if (
            not 0 <= number < task_count
            or trial.partition == "policy"
            and (
                key != f"{trial.key}.{worker['index']}" or number != run.plan["policy"].index(trial)
            )
            or trial.partition == "preview"
            and number != run.plan["preview"].index(trial)
        ):
            raise ValueError("wrong worker lane or attempt ordinal")
        # The two files may have different tails. Both must match this exact opening.
        summary = verify_opening(run.config, trial, opening["records"], worker, number)

    candidates: dict[str, _VerifiedEvidence] = {}
    audited_opening = None
    for kind, filename in (("trajectory", f"{base}.json"), ("journal", f"{base}.fault.json")):
        complete = kind == "trajectory"
        try:
            expected = results.get(key, receipt) if complete else NO_DIGEST
            if expected is None:
                # An unverified IPC result is not an unbound file. Its independent
                # journal, if present, can still establish a native receipt prefix.
                continue
            data = read_json(run.directory / filename, expected=expected, private=True)
            records = data["records"]
            if not complete and (
                type(records) is not list
                or not prefix_length <= len(records) <= prefix_length + limit
            ):
                continue
            prefix = records[:prefix_length]
            if (
                data.get("training_eligible", not complete or role == "policy") is not False
                or (complete or screen)
                and canonical(data["trial"]) != manifest_bytes
                or not complete
                and not screen
                and data["key"] != key
                or screen
                and data["teacher"] != teacher
                or prefix[-1]["checked_ns"] > released
                or not screen
                and canonical(dict(trial=manifest, records=prefix, allowed=allowed))
                != opening_bytes
            ):
                continue
            screen_opening = digest(prefix) if screen else None
            if screen_opening != audited_opening:
                # Reuse the audit only for the exact same opening in this attempt.
                summary = verify_opening(run.config, trial, prefix, worker, number)
                if matched is not None and (
                    "prefix" in matched
                    and matched["prefix"] != screen_opening
                    or canonical(matched["summary"]) != canonical(summary)
                    or canonical(matched["evidence"]) != canonical(prefix[0]["info"]["admission"])
                ):
                    continue
                audited_opening = screen_opening
            conflicting_draw = False
            if complete:
                receipts = _trajectory_receipts(
                    run, data, prefix_length - 1, branch, summary, allowed, released, role
                )
            else:
                receipts, conflicting_draw = _journal_receipts(
                    records, data["journal"], prefix_length - 1, allowed, released, limit
                )
            if receipts or conflicting_draw:
                candidates[kind] = _VerifiedEvidence(
                    screen_opening=screen_opening,
                    receipts=receipts,
                    binding=dict(
                        file=filename,
                        sha256=expected if isinstance(expected, str) else digest(data),
                        kind=kind,
                    ),
                    conflicting_draw=conflicting_draw,
                )
        except _BAD_EVIDENCE:
            continue
    return _reconcile(
        candidates.get("trajectory"),
        candidates.get("journal"),
        run.recipe.smoke.max_steps_per_segment,
        limit,
    )


def failure_interactions(run, totals, account):
    """Read a lower bound from owned stage evidence for an already trusted failure ledger.

    Keep the legacy totals as settlements. Only pending, registered dispatches
    can contribute extra steps, and recovery never approves an outcome or
    removes a reservation. Setup actions are not part of the interaction cap.
    """
    from ..runtime.processes import check_roster

    tasks = roster(run.plan, run.stage)
    reserved = run.recipe.smoke.max_steps_per_segment
    pending: dict[str, _PendingEvidence] = {}
    metadata = None
    if account["pending"]:
        try:
            if run.stage == "screen":
                metadata = read_json(run.directory / "matches.json", private=True)
                if (
                    metadata["stage"] != "screen"
                    or digest(metadata["bindings"]) != digest(run.identity["execution"]["handoff"])
                    or metadata["requested"] != len(run.plan["screen"])
                    or len(metadata["pairs"]) > len(run.plan["screen"])
                    or metadata["retained"] is not False
                    or metadata["training_eligible"] is not False
                ):
                    raise ValueError("foreign screen ledger")
            else:
                metadata = read_json(run.directory / "workers.json", private=True)
            count = (
                2
                if run.stage in ("screen", "evaluate")
                else (run.config.pretrain.producers + int(run.stage in ("train", "resume")))
            )
            check_roster(metadata["workers"], count)
        except _BAD_EVIDENCE:
            metadata = None
    results = account.get("pending_results", {})
    for key, released in account["pending"].items():
        entry: _PendingEvidence = dict(
            confirmed_steps=0,
            reserved_steps=reserved,
            unconfirmed_steps_upper_bound=reserved,
            evidence=None,
        )
        if metadata is not None:
            try:
                entry = _recover_attempt(
                    run, metadata, tasks[key], key, released, len(tasks), results
                )
            except _BAD_EVIDENCE:
                pass
        if key in results and results[key] is None:
            entry["unverified_result"] = True
        pending[key] = entry
    confirmed = sum(row["confirmed_steps"] for row in pending.values())
    return dict(
        settled_steps=totals["steps"],
        unsettled_confirmed_steps=confirmed,
        known_steps_lower_bound=totals["steps"] + confirmed,
        pending_reserved_steps=len(pending) * reserved,
        unconfirmed_steps_upper_bound=sum(
            row["unconfirmed_steps_upper_bound"] for row in pending.values()
        ),
        pending=pending,
    )

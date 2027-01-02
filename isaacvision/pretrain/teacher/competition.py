"""Compare two independent actors at every registered, matched game opening."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import NamedTuple

from PIL import Image

from isaacvision.config import Config
from isaacvision.gym.admission.save import baseline_digest

from ..evaluation.replay import checked_trace
from ..runtime.artifacts import canonical, digest, new_directory, publish, read_json
from ..runtime.processes import check_roster, collect, game_workers, receive
from ..scenario.evidence import frame_writer, verify_frame
from ..scenario.live import match, match_source, prepare
from ..scenario.recipe import Recipe
from ..scenario.schedule import Trial
from .live import group_for, snapshot
from .rollout import demonstrate, review, review_projection

_PURPOSE = {
    "selection": "selection",
    "confirmation": "confirmation",
    "handoff": "rules",
    "screen": "screen",
}


class ScreenAccounting(NamedTuple):
    """Track each dispatched side of a screening match.

    Notes:
        All callbacks run in the supervisor. A result stays pending until
        its matching file has independently established the number of actions.

    Attributes:
        dispatch (Callable): Reserve a trial key and return the monotonic grant time in ns.
        reported (Callable): Mark a key as having received an unverified worker reply.
        settle (Callable): Debit the verified step count and bind the trajectory digest.
    """

    dispatch: Callable[[str], int]
    reported: Callable[[str], None]
    settle: Callable[[str, int, str], None]


def _image(path, rgb):
    with path.open("xb") as stream:
        Image.fromarray(rgb).save(stream, format="PNG", compress_level=1)


def _worker(config, recipe, index, env, port, directory, trials, image_budget, deadline):
    wait = config.pretrain.queue_timeout
    write = frame_writer(directory, budget_bytes=image_budget) if image_budget else None
    while port.poll(wait):
        number = port.recv()
        if number is None:
            return
        if type(number) is not int or not 0 <= number < len(trials):
            raise ValueError("unregistered teacher trial")
        trial = trials[number]
        branch = trial.binding(recipe)[1]
        path = directory / f"{number:02d}-{index}"
        latest = None
        pending, journal = [], []
        name = None

        def store(rgb, record, pending=pending, number=number):
            nonlocal latest
            latest = rgb
            pending.append(record)
            if write:
                write(f"{number:02d}-{index}-{record['j']:03d}", rgb)

        def observe(step, rgb, row, decision, number=number):
            if step == 1:
                port.send(("acting", number))

        try:
            opening = prepare(env, recipe, trial, store=store)
            group = group_for(snapshot(opening.records[-1], opening=True), dict(branch.public_goal))
            port.send(
                (
                    "opening",
                    dict(
                        trial=trial.key,
                        summary=opening.summary,
                        group=group,
                        evidence=opening.records[0]["info"]["admission"],
                        prefix=digest(opening.records),
                    ),
                )
            )
            if not port.poll(max(0, min(wait, deadline - monotonic()))):
                raise TimeoutError("waiting for matched opponent")
            name = port.recv()
            if name is None:
                return
            trace, verification = demonstrate(
                config,
                recipe,
                env,
                opening,
                name,
                deadline=deadline,
                store=store,
                observe=observe,
                cancel=port.poll,
                journal=journal,
            )
            receipt = publish(path.with_suffix(".json"), trace)
            port.send(("result", dict(verification, sha256=receipt)))
        except Exception:
            if latest is not None and not write:
                _image(path.with_suffix(".fault.png"), latest)
            publish(
                path.with_suffix(".fault.json"),
                dict(
                    trial=trial.manifest(),
                    teacher=name,
                    records=pending,
                    journal=journal,
                    training_eligible=False,
                ),
            )
            raise
    raise TimeoutError("idle comparison instance")


def _check_origin(info, worker, number):
    if any(info[k] != worker[k] for k in ("instance", "save_id")) or info["run"] != number + 2:
        raise ValueError("foreign or discontinuous comparison start")


def _check_pair(trial: Trial, starts: list[dict], reference: dict[str, dict]) -> str:
    first = starts[0]
    if not first["group"].startswith(trial.scenario + "."):
        raise ValueError("wrong visible group")
    for start in starts[1:]:
        if start["group"] != first["group"]:
            raise ValueError("different visible groups")
        match(first["summary"], start["summary"])
    match_source(reference, trial, first["summary"])
    return first["group"]


def _names(trial: Trial, names: tuple[str, ...], ordinal: int, number: int) -> list[str]:
    order = list(reversed(names) if ordinal % 2 else names)
    if trial.partition == "rules":
        order.append("inactive_control" if number % 2 else "positive_control")
    return order


def _pair(trial: Trial, teachers: tuple[str, ...], group: str, names: list[str], sides: list[dict]):
    if [side["teacher"] for side in sides] != names:
        raise ValueError("candidate substituted during the match")
    pair: dict[str, object] = dict(
        key=trial.key,
        source=trial.source,
        scenario=trial.scenario,
        group=group,
        teachers=list(teachers),
        sides=sides[:2],
    )
    if len(sides) == 3:
        control = sides[2]
        expected = names[2] == "positive_control"
        if (
            control["qualified"]
            or control["score"]["success"] != expected
            or control["score"]["timeout"] == expected
        ):
            raise ValueError("reference control did not reproduce its registered outcome")
        pair["control"] = control
    return pair


def _attempts(data):
    # Match approval is atomic. Neither side of an incomplete match can
    # contribute a verified win. Still debit every dispatched attempt.
    pending = len(data.get("pending", {}).get("started", []))
    outcomes = [
        side
        for pair in data["pairs"]
        for side in (*pair["sides"], *([pair["control"]] if "control" in pair else []))
    ]
    total = len(outcomes) + pending
    successes = sum(side["score"]["success"] for side in outcomes)
    return dict(
        started=total,
        successes=successes,
        unknown=pending,
        completion_rate=successes / total if total else None,
    )


def _screen_pair(
    config: Config,
    recipe: Recipe,
    trial: Trial,
    root: Path,
    number: int,
    openings: list[dict],
    sides: list[dict],
    grants: list[int],
    account: ScreenAccounting,
) -> None:
    """Bind each side to its released draws, then score the same verified receipts."""
    checked = []
    for index, (opening, side) in enumerate(zip(openings, sides, strict=True)):
        trace = read_json(root / f"{number:02d}-{index}.json", expected=side["sha256"])
        prefix = trace["records"][: 1 + len(trial.setup)]
        info = prefix[0]["info"]
        if (
            trace["kind"] != "teacher"
            or trace["teacher"] != side["teacher"]
            or trace["group"] != opening["group"]
            or digest(prefix) != opening["prefix"]
            or ("cold_start" in info) != (number == 0)
            or canonical(info["admission"]) != canonical(opening["evidence"])
            or canonical(trace["summary"]) != canonical(opening["summary"])
        ):
            raise ValueError("screen trajectory does not match the released opening")
        scorer, rows = checked_trace(config, recipe, trial, trace)
        # Both preparations precede the first grant. Only a checked first action
        # on the first lane permits the supervisor to release its opponent.
        if (
            rows[0]["checked_ns"] > grants[0]
            or trace["goal_ready_ns"] < grants[index]
            or index == 0
            and rows[1]["checked_ns"] > grants[1]
        ):
            raise ValueError("action before matched openings or out of order")
        claimed = side["score"]["steps"]
        if type(claimed) is not int or claimed != len(rows) - 1:
            raise ValueError("screen count differs from its receipts")
        account.settle(f"{trial.key}.{index}", len(rows) - 1, side["sha256"])
        checked.append((trace, scorer, rows))
    for side, (trace, scorer, rows) in zip(sides, checked, strict=True):
        verdict, _ = review_projection(config, trace, scorer, rows)
        if canonical(dict(verdict, sha256=side["sha256"])) != canonical(side):
            raise ValueError(f"match replay disagrees at {trial.key}")


def collect_pairs(
    config: Config,
    recipe: Recipe,
    plan: dict[str, tuple[Trial, ...]],
    directory: Path,
    stage: str,
    *,
    deadline: float,
    bindings: dict,
    retain: bool = False,
    progress: Callable[[int, dict, float], None] | None = None,
    account: ScreenAccounting | None = None,
) -> dict:
    """Collect once into a fresh directory; never retry or replace a failed match.

    Both clients must finish preparation before the first actor starts.
    The actor making the first move alternates within each visible group.
    A third isolated client reproduces the positive and inactive controls
    at handoff. Only controls and development traces may retain images.
    Screen reserves each turn at dispatch and settles it from its bound trace.
    """
    if stage not in _PURPOSE or stage == "screen" and retain or monotonic() >= deadline:
        raise ValueError("invalid comparison scope or budget")
    trials = plan[_PURPOSE[stage]]
    count = 3 if stage == "handoff" else 2
    image_budget = (config.pretrain.disk_gib << 30) // count if retain else 0
    root = new_directory(directory, stage)
    started = monotonic()
    pairs = []
    data: dict = dict(
        bindings=bindings,
        stage=stage,
        requested=len(trials),
        training_eligible=False,
        retained=retain,
        pairs=pairs,
        complete=False,
    )
    groups, reference = Counter(), {}
    try:
        with game_workers(
            config,
            count,
            _worker,
            root,
            trials,
            image_budget,
            deadline,
            recipe_digest=recipe.digest,
            deadline=deadline,
        ) as (ports, workers):
            data["workers"] = workers
            for number, trial in enumerate(trials):
                if monotonic() >= deadline:
                    raise TimeoutError("comparison budget exhausted")
                started_names: list[str] = []
                pending = dict(trial=trial.manifest(), started=started_names, matched=False)
                data["pending"] = pending
                for port in ports:
                    port.send(number)
                until = min(deadline, monotonic() + config.pretrain.queue_timeout)
                openings = collect(ports, "opening", until)
                pending["openings"] = openings
                for opening, worker in zip(openings, workers, strict=True):
                    if opening["trial"] != trial.key:
                        raise ValueError("wrong comparison task")
                    _check_origin(opening["evidence"], worker, number)
                group = _check_pair(trial, openings, reference)
                pending["matched"] = True
                teachers = trial.binding(recipe)[1].teachers
                names = _names(trial, teachers, groups[group], number)
                groups[group] += 1
                grants = []
                for index, (port, name) in enumerate(zip(ports, names, strict=True)):
                    if account is not None:
                        grants.append(account.dispatch(f"{trial.key}.{index}"))
                    port.send(name)
                    started_names.append(name)
                    if receive(port, "acting", until) != number:
                        raise ValueError("foreign start acknowledgement")
                if account is None:
                    sides = collect(ports, "result", until)
                else:
                    sides = collect(
                        ports,
                        "result",
                        until,
                        on_receive=lambda i, key=trial.key: account.reported(f"{key}.{i}"),
                    )
                pair = _pair(trial, teachers, group, names, sides)
                if account is not None:
                    _screen_pair(
                        config, recipe, trial, root, number, openings, sides, grants, account
                    )
                pairs.append(pair)
                del data["pending"]
                if progress:
                    progress(number, pair, monotonic() - started)
        if baseline_digest(config.isolated_baseline()) != bindings["baseline"]:
            raise ValueError("baseline changed during comparison")
        if monotonic() > deadline:
            raise TimeoutError("comparison exceeded deadline")
        data["complete"] = True
    except Exception as exc:
        data["failure"] = str(exc)
        raise
    finally:
        data["attempts"] = _attempts(data)
        data["elapsed"] = monotonic() - started
        publish(root / "matches.json", data)
    return data


def replay_pairs(config, recipe, plan, directory, stage, *, bindings):
    """Rebuild the entire competition from receipts, independent of the stored rankings."""
    trials = plan[_PURPOSE[stage]]
    root = directory / stage
    data = read_json(root / "matches.json")
    if (
        data["complete"] is not True
        or data["training_eligible"] is not False
        or data["stage"] != stage
        or canonical(data["bindings"]) != canonical(bindings)
        or data["requested"] != len(trials)
        or len(data["pairs"]) != len(trials)
        or type(data["retained"]) is not bool
        or "pending" in data
        or data["attempts"] != _attempts(data)
        or stage == "screen"
        and data["retained"]
    ):
        raise ValueError("missing, stale or incomplete match ledger")
    check_roster(data["workers"], 3 if stage == "handoff" else 2)
    groups, reference = Counter(), {}
    for number, (trial, saved) in enumerate(zip(trials, data["pairs"], strict=True)):
        branch = trial.binding(recipe)[1]
        offset = len(trial.setup)
        track_geometry = branch.public_goal.get("verb") in ("switch", "drop")
        starts, sides, ready, begins, receipts = [], [], [], [], []
        claims = [*saved["sides"]]
        if stage == "handoff":
            claims.append(saved["control"])
        for index, (claim, worker) in enumerate(zip(claims, data["workers"], strict=True)):
            file = root / f"{number:02d}-{index}.json"
            trace = read_json(file, expected=claim["sha256"])
            info = trace["records"][0]["info"]
            _check_origin(info["admission"], worker, number)
            if (number == 0) != ("cold_start" in info):
                raise ValueError("missing or unexpected cold start")
            verdict = review(config, recipe, trial, trace)
            if data["retained"]:
                for frame, row in enumerate(trace["records"]):
                    verify_frame(
                        root / f"{number:02d}-{index}-{frame:03d}.png",
                        row,
                        geometry=frame <= offset or track_geometry,
                    )
            ready.append(trace["records"][offset]["checked_ns"])
            begins.append(trace["decisions"][0]["begin_ns"])
            receipts.append(trace["records"][offset + 1]["checked_ns"])
            starts.append(dict(group=trace["group"], summary=trace["summary"]))
            sides.append(dict(verdict, sha256=claim["sha256"]))
        if max(ready) > min(begins) or any(
            a > b for a, b in zip(receipts[:-1], begins[1:], strict=True)
        ):
            raise ValueError("action before matched openings or out of order")
        group = _check_pair(trial, starts, reference)
        names = _names(trial, branch.teachers, groups[group], number)
        groups[group] += 1
        if canonical(_pair(trial, branch.teachers, group, names, sides)) != canonical(saved):
            raise ValueError(f"match replay disagrees at {trial.key}")
    return data

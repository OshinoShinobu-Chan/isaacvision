"""Screen fresh matched starts while keeping the confirmed primary teacher fixed."""

from ..runtime.artifacts import digest, publish, verify_file
from ..teacher.competition import ScreenAccounting, collect_pairs, replay_pairs
from ..teacher.live import group_weights
from ..teacher.ranking import rank


def intersect(handoff, report):
    """Do not promote a new candidate, drop a required group or recycle development starts."""
    chosen = handoff["selected"]
    groups = set(chosen)
    if (
        not chosen
        or groups != set(report["qualified"])
        or groups != set(handoff["qualified"])
        or set(handoff["development"]).intersection(report["sources"])
    ):
        raise ValueError("missing teacher groups or previously used sources")
    qualified = {
        key: [name for name in old if name in report["qualified"][key]]
        for key, old in handoff["qualified"].items()
    }
    gaps = [key for key, name in chosen.items() if name not in qualified[key]]
    if gaps:
        raise ValueError(f"screen did not confirm every registered primary: {sorted(gaps)}")
    return dict(
        selected=dict(chosen),
        qualified=qualified,
        backups={
            k: [name for name in names if name != chosen[k]] for k, names in qualified.items()
        },
        handoff=handoff["evidence"],
        screen=digest(report),
        training_eligible=False,
    )


def _table(run, matches_hash: str, report: dict) -> dict:
    selected = intersect(run.identity["teachers"], report)
    return dict(selected, run=run.id, binding=run.binding, matches=matches_hash)


def authorized(run):
    """Recheck each receipt before dispatching the first production rollout."""
    matches = replay_pairs(
        run.config,
        run.recipe,
        run.plan,
        run.root,
        "screen",
        bindings=run.identity["execution"]["handoff"],
    )
    report = rank(matches["pairs"], group_weights(run.recipe))
    table = _table(run, digest(matches), report)
    table_hash = digest(table)
    root = run.root / "screen"
    verify_file(root / "ranking.json", expected=table["screen"])
    verify_file(root / "teachers.json", expected=table_hash)
    if table_hash != run.history["screen"]["table"]:
        raise ValueError("untrusted production teacher table")
    return table


def screen(run):
    """Run just the prescribed two-way matches; never forward these trajectories for updates."""
    trials = run.plan["screen"]
    budget = run.budget

    def dispatch(key: str) -> int:
        run.guard()
        return budget.begin(key)

    def progress(number, pair, seconds):
        run.event("screen", digest(pair))
        print(f"screen {number + 1}/{len(trials)} {pair['group']} {seconds:.2f}s", flush=True)
        chosen = run.identity["teachers"]["selected"].get(pair["group"])
        if [s["qualified"] for s in pair["sides"] if s["teacher"] == chosen] != [True]:
            raise ValueError(f"unqualified or missing primary at {pair['key']}")

    matches = collect_pairs(
        run.config,
        run.recipe,
        run.plan,
        run.root,
        "screen",
        deadline=budget.deadline,
        bindings=run.identity["execution"]["handoff"],
        account=ScreenAccounting(dispatch, budget.reported, budget.finish),
        progress=progress,
    )
    # The supervisor already replayed both sides of every pair. Check only
    # for file replacement during subsequent matches before using its verdicts.
    matches_hash = digest(matches)
    verify_file(run.directory / "matches.json", expected=matches_hash)
    for number, pair in enumerate(matches["pairs"]):
        for index, side in enumerate(pair["sides"]):
            verify_file(run.directory / f"{number:02d}-{index}.json", expected=side["sha256"])
    report = rank(matches["pairs"], group_weights(run.recipe))
    publish(run.directory / "ranking.json", report)
    table = _table(run, matches_hash, report)
    table_id = publish(run.directory / "teachers.json", table)
    return dict(
        table=table_id,
        matches=table["matches"],
        pairs=len(matches["pairs"]),
        attempts=matches["attempts"],
        workers=matches["workers"],
        sources=len(report["sources"]),
        qualified=table["qualified"],
        selected=table["selected"],
        training_eligible=False,
        seconds=matches["elapsed"],
    )

"""Exercise both command routes without creating a GPU, browser or game."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.models.worldtoken.spec import trainable_shapes
from isaacvision.pretrain.dashboard.progress import Progress
from isaacvision.pretrain.data.windows import accounting, rounds
from isaacvision.pretrain.pipeline import ledger, stream
from isaacvision.pretrain.runtime.artifacts import digest, new_directory, publish, read_json
from isaacvision.pretrain.runtime.budget import Budget, recount, timestamp
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.training.metrics import learning_rate


class _Pool:
    def __init__(self, capacity, *, timeout):
        self.capacity = capacity
        self.live = set()
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.live.clear()
        self.closed = True

    def stats(self):
        return dict(readers=0, free=self.capacity - len(self.live), capacity=self.capacity)

    def retire(self, ticket):
        self.live.remove(ticket)


class _Episode:
    def __init__(self, trial):
        self.ticket = trial.key
        self.scope = trial.partition
        self.n = 71 if trial.case == "drop_card" else 23

    def __len__(self):
        return self.n


def _trace(trial):
    return dict(
        goal={"verb": "pickup", "object": trial.case},
        records=[
            dict(
                pixels=dict(
                    player=[100],
                    coin=[100 + trial.placement.side],
                    key=[100 - trial.placement.side],
                ),
                rgb=digest(trial.key),
            )
        ],
        allowed=[0, 1],
        summary={"source": trial.source},
    )


class _Learner:
    def __init__(self, run):
        self.run = run
        self.current = 0
        self.startup, self.checks = {}, {}
        run.log.append("initialize")

    def advance(self, pool, episodes, samples, windows, step):
        run = self.run
        assert self.current + 1 == step
        assert all(w.key in pool.live for w in windows)
        assert all(ep.scope == "train" for ep in episodes.values())
        assert all(samples[w.key]["key"] == w.key for w in windows)
        if step == 1:
            run.debit(1)
            self.checks["reference"] = True
        run.debit(step)
        run.log.append(("update", step))
        self.current = step
        size = run.settings.microbatch
        return dict(
            microbatches=[
                dict(
                    targets=sum(map(len, windows[i : i + size])),
                    windows=[
                        dict(key=w.key, start=w.start, stop=w.stop) for w in windows[i : i + size]
                    ],
                )
                for i in range(0, len(windows), size)
            ],
            step=step,
            optimizer_step=step,
            targets=sum(map(len, windows)),
            lr=learning_rate(run.settings, step),
            frozen="constant",
            begin_ns=10 * step,
            compute_begin_ns=10 * step + 1,
            compute_end_ns=10 * step + 7,
            end_ns=10 * step + 9,
            loss=1.0,
            grad=2.0,
            clipped=1.0,
            change=0.1,
            gradients=dict.fromkeys(trainable_shapes(), 1.0),
            deltas=dict.fromkeys(trainable_shapes(), 0.1),
            costs={"seconds": {}},
            accuracy=0.1,
            press_f1=None,
            release_f1=None,
        )

    def export(self, step):
        assert step == self.current
        self.run.log.append(("publish", step))
        return {"step": step, "parameters": digest(step)}

    def save(self, registration, cursor):
        assert self.current == cursor["cursor"]["step"]
        self.run.log.append(("save", self.current))
        return dict(weights=digest(self.current), frozen="constant", state=digest(cursor))

    def restore(self, registration, cursor, checkpoint):
        assert checkpoint["state"] == digest(cursor)
        self.current = cursor["cursor"]["step"]
        self.run.log.append(("restore", self.current))
        return {"step": self.current, "matched": True}

    def debug(self, pool, trials, episodes, samples, registration, cursor, checkpoint):
        assert self.current == 12
        assert all(t.partition == "debug" and t.key in pool.live for t in trials)
        assert set(samples) == {t.key for t in trials}
        self.run.log.append("debug")
        return {"unchanged": True, "training_eligible": False}


def _produce(run, pool, table, teachers, refs, trials, *, preview, train):
    if run.stage == "resume" and not run.budget.attempts:
        assert refs == {t.source: _trace(t)["summary"] for t in rounds(run.plan)[0]}
    run.log.append(("collect", [t.key for t in trials]))
    cohort, proof = stream.Cohort(), None
    if preview:
        _, trial, actor, index = preview
        assert actor["step"] == 2 * index
        run.log.append(("preview", actor["step"]))
        run.budget.begin(trial.key)
        run.budget.finish(trial.key, 4, digest(trial.key))
        proof = dict(
            key=trial.key,
            snapshot=actor["step"],
            parameters=actor["parameters"],
            training_eligible=False,
        )
        train()
    for trial in trials:
        run.budget.begin(trial.key)
        refs.setdefault(trial.source, _trace(trial)["summary"])
        episode = cohort.episodes[trial.key] = _Episode(trial)
        pool.live.add(episode.ticket)
        cohort.samples[trial.key] = dict(key=trial.key)
        checksum = publish(run.directory / f"{trial.key}.json", dict(key=trial.key))
        run.budget.finish(trial.key, len(episode), checksum)
        hud = dict(
            keys=int(trial.case == "ordinary_key"), golden_key=trial.case == "golden_key_only"
        )
        trace = dict(
            goal=dict(trial.binding(run.recipe)[1].public_goal),
            score=dict(steps=len(episode), mistakes=0, success=True, recovery=None),
            records=[
                *({} for _ in trial.setup),
                {"hud": hud},
                *({"info": {"received": 0}} for _ in range(len(episode))),
            ],
        )
        run.progress.approved(trial, trace, trial.partition, {"trace": checksum})
        cohort.details[trial.key] = dict(
            source=trial.source,
            steps=len(episode),
            stage=run.stage,
            published_ns=1,
            trace=checksum,
            approval=publish(run.directory / f"{trial.key}.approval.json", dict(trace=checksum)),
        )
    return cohort, proof, dict(keys=[t.key for t in trials])


@contextmanager
def _team(run, pool):
    run.pools.append(pool)
    yield ["a", "b"], [] if run.stage == "pause" else ["model"]
    run.log.append("close")


def _metrics(run, commits, previews, timeline):
    local = [entry for entry in commits if entry["stage"] == run.stage]
    ids = [(w["key"], i) for e in local for w in e["windows"] for i in range(w["start"], w["stop"])]
    return dict(unique=len(set(ids)), targets=len(ids), updates=len(local))


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    config = load_config(DEFAULT_CONFIG)
    recipe = load_recipe(config.pretrain.recipe)
    plan = schedule(recipe, config.pretrain)
    history = dict(
        check=dict(
            initial={"parameters": digest(0)}, initial_training=digest("train"), frozen="constant"
        ),
        screen=dict(table=digest({"primary": "teacher"})),
    )
    current = dict(segments=64, steps=1000, updates=4, setup=0)
    epoch = timestamp()
    runs = []
    monkeypatch.setattr(stream, "_learner", _Learner)
    monkeypatch.setattr(stream, "team", _team)
    monkeypatch.setattr(stream, "FramePool", _Pool)
    monkeypatch.setattr(stream, "authorized", lambda run: {"primary": "teacher"})
    monkeypatch.setattr(stream, "produce", _produce)
    monkeypatch.setattr(stream, "_measurements", _metrics)
    monkeypatch.setattr(ledger, "_episode", lambda run, root, t, *args: _trace(t))

    def execute(stage):
        root = new_directory(tmp_path, stage)
        run = SimpleNamespace(
            stage=stage,
            id="a" * 20,
            binding=digest("owner"),
            history=history.copy(),
            settings=config.pretrain,
            recipe=recipe,
            plan=plan,
            root=tmp_path,
            directory=root,
            identity=dict(sources=digest("sources"), execution=dict(configuration=digest("cfg"))),
            prior=current.copy(),
            log=[],
            pools=[],
        )
        runs.append(run)
        run.budget = Budget(epoch, recipe, plan, stage, run.prior, root)
        run.progress = Progress(run)
        run.guard, run.event, run.debit = run.budget.check, run.progress.event, run.budget.debit
        data = stream.train(run)
        costs = recount(plan, stage, run.budget.record())
        for key, value in costs.items():
            current[key] += value
        assert all(pool.closed for pool in run.pools)
        assert run.progress.pool is None
        history[stage] = json.loads(json.dumps(data))
        return history[stage]

    return execute, runs


@pytest.mark.parametrize("pause", [True, False])
def test_stream_covers_fixed_actions_restores_once_and_excludes_debug(
    experiment, pause, monkeypatch
):
    audits = []

    def audit(plan, entries, reuse=None):
        audits.append(("boundary" if "report" in entries[-1] else "plan", len(entries)))
        if "report" not in entries[-1]:
            assert reuse is not None
        return accounting(plan, entries, reuse)

    monkeypatch.setattr(ledger, "accounting", audit)
    execute, runs = experiment
    if pause:
        first = execute("pause")
        assert first["cursor"]["step"] == 2 and len(first["cursor"]["remaining"]) == 20
        assert runs[0].budget.updates == [1, 1, 2]
        assert runs[0].log.index("close") < runs[0].log.index(("update", 1))
        assert not first["previews"] and first["debug"] is None
        result = execute("resume")
        assert runs[1].log[0:2] == ["initialize", ("restore", 2)]
        assert runs[1].budget.updates == list(range(3, 13))
        assert runs[1].pools[0] is not runs[0].pools[0]
        assert first["commits"] == result["commits"][:2]
        assert result["restored"]["matched"]
    else:
        result = execute("train")
        assert runs[0].budget.updates == [1, *range(1, 13)]
        assert result["restored"] is None
    run = runs[-1]
    assert result["checks"]["reference"] and result["debug"]["unchanged"]
    assert run.log.index("close") < run.log.index("debug")
    assert result["cursor"] == accounting(run.plan, result["commits"])
    assert result["cursor"]["remaining"] == []
    assert result["cursor"]["unique"] == 21 * 23 + 3 * 71
    assert result["cursor"]["sources"] == 11 and result["cursor"]["peak_uses"] <= 4
    assert result["goals"]["swapped_layout"] == 2
    assert [item["step"] for item in result["curves"]] == list(range(1, 13))
    assert [p["snapshot"] for p in result["previews"]] == [2, 4, 6, 8]
    assert run.budget.totals()["segments"] == 96 and run.budget.totals()["updates"] == 17
    for step in (2, 4, 6, 8):
        i = run.log.index(("preview", step))
        assert run.log[i + 1] == ("update", step + 1)
    assert result["actor"] == {"step": 12, "parameters": digest(12)}
    assert read_json(run.directory / "restart-12.json")["snapshot"]["next_lr"] is None
    assert audits == [
        ("plan", 1),
        ("plan", 2),
        ("boundary", 2),
        *([("boundary", 2)] if pause else []),
        *(("plan", step) for step in range(3, 13)),
        ("boundary", 12),
    ]


@pytest.mark.parametrize(
    "corrupt", ["cursor", "cursor_number", "actor", "actor_number", "opening", "file", "checks"]
)
def test_stale_pause_is_refused_before_a_model_or_game_starts(experiment, corrupt):
    execute, runs = experiment
    first = execute("pause")
    if corrupt == "cursor":
        first["cursor"]["remaining"].pop()
    elif corrupt == "cursor_number":
        first["cursor"]["next_cohort"] = True
    elif corrupt == "actor":
        first["actor"]["step"] = 1
    elif corrupt == "actor_number":
        first["actor"]["step"] = 2.0
    elif corrupt == "opening":
        first["boundary"] = digest("substituted")
    elif corrupt == "file":
        (runs[0].directory / "restart-02.json").write_bytes(b"{}\n")
    else:
        first["checks"] = {}
    with pytest.raises(ValueError):
        execute("resume")
    assert runs[1].log == [] and runs[1].budget.updates == []
    assert not runs[1].budget.attempts


@pytest.mark.parametrize("fault", ["optimizer", "plan"])
def test_failed_update_keeps_plan_and_charges_without_publishing_or_saving(
    experiment, monkeypatch, fault
):
    execute, runs = experiment
    advance = _Learner.advance

    def reject(learner, *args):
        report = advance(learner, *args)
        if fault == "optimizer":
            raise ValueError("inconsistent master parameter or AdamW step")
        (learner.run.directory / "plan-01.json").write_bytes(b"{}\n")
        return report

    monkeypatch.setattr(_Learner, "advance", reject)
    with pytest.raises(ValueError, match="AdamW step" if fault == "optimizer" else "evidence hash"):
        execute("pause")
    run = runs[0]
    assert run.budget.updates == [1, 1]
    assert run.progress.history()["curves"] == []
    assert (run.directory / "plan-01.json").is_file()
    assert not list(run.directory.glob("update-*.json"))
    assert not list(run.directory.glob("commit-*.json"))
    assert not list(run.directory.glob("restart-*.json"))
    assert run.pools[0].closed

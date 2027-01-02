"""Exercise the throughput coordinator with synthetic frames and native log summaries."""

import json
from contextlib import contextmanager
from dataclasses import replace
from itertools import cycle, islice
from threading import Event
from time import monotonic_ns
from unittest.mock import patch

import pytest

from isaacvision.gym.bridge.actions import BASE_ACTIONS, CANDIDATES
from isaacvision.gym.bridge.protocol import FRAME_FIELDS, game_seed
from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.diagnostics import throughput, verify
from tests.gym.diagnostics.test_verify import (
    _BASELINE,
    _RUNTIME,
    _episode,
    _proof,
    _report,
    _state,
)

_SOURCES = {"synthetic": "d" * 64}


def _fake_runtime(config):
    return _RUNTIME.copy()


def _fake_sources(config):
    return _SOURCES.copy()


class _UnreadablePixels:
    def __reduce__(self):
        raise AssertionError("the RGB observation crossed a process boundary")


class _FakeGame:
    def __init__(self, config, index):
        self.mode = config.paths.action_report.stem
        self.replica = index + 1
        self.instance = f"{self.replica:032x}"
        self.isolation = dict(
            display=f":{index}",
            port=5000 + index,
            prefix=f"isaacvision-fake-{index}",
            save_id=f"{self.replica if self.mode != 'shared-save' else 0:064x}",
        )
        self.control = config.runtime.control
        self.allowed = frozenset(CANDIDATES)
        self.segment = f"{self.instance}:2"
        self.pause_renders = config.display.pause_renders
        self.root = config.paths.temp_dir

    def reset(self, *, seed):
        encoded = game_seed(seed)
        self.state = _episode((), self.instance, 0, self.pause_renders, self.replica)["start"]
        self.state["seed"] = encoded
        self.ready = monotonic_ns()
        cold_start = _proof(1, game_seed(self.replica), 18, self.replica)
        cold_start["save_id"] = self.isolation["save_id"]
        admission = _proof(2, encoded, 10, self.replica)
        admission["save_id"] = self.isolation["save_id"]
        return _UnreadablePixels(), dict(
            kind="reset",
            seed=encoded,
            instance=self.instance,
            segment=self.segment,
            paused=False,
            state=self.state,
            ready_ns=self.ready,
            cold_start=cold_start,
            admission=admission,
        )

    def step(self, mask):
        (self.root / f"step-{self.replica}").touch()
        if self.mode == "stalled-step":
            Event().wait()
        selected_ns, dispatched_ns, response_ns = (monotonic_ns() for _ in range(3))
        old = self.state
        new, _ = _state(old, old["step"] + 1, mask, 2, self.pause_renders)
        self.state = new
        old_ready, self.ready = self.ready, monotonic_ns()
        return (
            _UnreadablePixels(),
            0,
            False,
            False,
            dict(
                kind="step",
                instance=self.instance,
                segment=self.segment,
                source_ready_ns=old_ready,
                source_tick=old["tick"],
                source_present=old["present"],
                proposed=mask,
                selected=mask,
                dispatched=mask,
                received=mask,
                state=new,
                selected_ns=selected_ns,
                dispatched_ns=dispatched_ns,
                response_ns=response_ns,
                ready_ns=self.ready,
                paused=False,
                paired=True,
                valid=True,
                dropped=0,
                intervening_renders=1,
                identical_pixels=True,
                terminated=False,
                truncated=False,
                unrelated_path="/private/should-not-be-published",
            ),
        )


class _TamperedPipe:
    def __init__(self, channel, mode):
        self.channel = channel
        self.mode = mode
        self.previous_return = None

    def __getattr__(self, name):
        return getattr(self.channel, name)

    def __enter__(self):
        self.channel.__enter__()
        return self

    def __exit__(self, *exc):
        return self.channel.__exit__(*exc)

    def send(self, message):
        kind, value = message
        if kind == "ready":
            if self.mode == "missing-cold":
                del value["cold_start"]
            if self.mode == "foreign-proof":
                value["admission"]["instance"] = "f" * 32
        elif kind == "step":
            if self.mode == "bad-receipt":
                value["state"]["input_tick"] -= 1
            if self.mode == "other-room":
                value["state"]["room"] += 1
            if self.mode == "missing-queries":
                value["state"]["triggered_queried"] = 0
            if self.mode == "outside-scene":
                value["state"]["x"] += 100
            if self.mode == "out-of-order":
                value["response_ns"] = value["selected_ns"] - 1
            if self.mode == "overlapping-calls" and self.previous_return is not None:
                value["called_ns"] = self.previous_return - 1
            self.previous_return = value["returned_ns"]
        elif kind == "closed" and self.mode == "bad-resources":
            value[1]["process"]["user_s"] = -1.0
        self.channel.send(message)


def _fake_worker(config, index, seed, steps, channel):
    @contextmanager
    def fake_open(*, config):
        try:
            yield _FakeGame(config, index)
            if config.paths.action_report.stem == "late-admission":
                raise ValueError("synthetic failure during final admission recheck")
        finally:
            (config.paths.temp_dir / f"closed-{index + 1}").touch()

    with (
        patch.object(throughput, "open_game", fake_open),
        patch.object(throughput, "runtime_identity", _fake_runtime),
        patch.object(throughput, "source_hashes", _fake_sources),
    ):
        throughput._worker(
            config, index, seed, steps, _TamperedPipe(channel, config.paths.action_report.stem)
        )


@pytest.fixture
def config(tmp_path, monkeypatch):
    for module in (throughput, verify):
        monkeypatch.setattr(module, "runtime_identity", _fake_runtime)
        monkeypatch.setattr(module, "source_hashes", _fake_sources)
    defaults = load_config(DEFAULT_CONFIG, hide_minimap=False)
    base = replace(defaults.admission, baseline_sha256=_BASELINE)
    paths = replace(
        defaults.paths,
        game_dir=tmp_path / "game",
        temp_dir=tmp_path,
        action_report=tmp_path / "actions.json",
    )
    paths.action_report.write_bytes(b"synthetic comparison artifact")
    return replace(defaults, paths=paths, admission=base)


def _mode(config, name):
    path = config.paths.action_report.with_name(f"{name}.json")
    path.write_bytes(config.paths.action_report.read_bytes())
    return replace(config, paths=replace(config.paths, action_report=path))


def test_single_spawn_emits_path_free_recomputable_timings(config, tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "_worker", _fake_worker)
    comparison = _report(config.display.pause_renders)
    for control in ("mod", "keyboard"):
        comparison[control]["metadata"]["sources"] = _SOURCES.copy()
    config.paths.action_report.write_text(json.dumps(comparison, separators=(",", ":")))
    output = tmp_path / "throughput.json"
    assert throughput.run_throughput(config, instances=1, steps=6, output=output)
    text = output.read_text()
    report = json.loads(text)
    assert report["passed"] is True and report["training_eligible"] is False
    assert report["version"] == 3
    assert report["game"] == "v1.7.9b.J835"
    assert report["render"] == {
        **throughput.render_settings(config),
        "screen": config.display.screen,
    }
    assert "game_sha256" not in text
    assert report["strict_dispatch_overlap"] is None
    assert "/private/" not in text and str(tmp_path) not in text
    (session,) = report["sessions"]
    assert session["seed"] == config.runtime.comparison_seed
    assert session["cold_start"]["run"] == 1 and session["admission"]["run"] == 2
    assert session["cold_start"]["instance"] == session["instance"]
    assert session["admission"]["save_id"] == session["isolation"]["save_id"]
    assert set(session["start"]) == set(FRAME_FIELDS)
    assert all(row["state"].keys() == set(FRAME_FIELDS) for row in session["steps"])
    assert [row["received"] for row in session["steps"]] == report["script_cycle"][0]
    assert session["ready_ns"] <= report["released_ns"] <= session["gate_seen_ns"]
    metrics = report["metrics"]
    last_ready = session["steps"][-1]["ready_ns"]
    assert metrics["validated_steps"] == 6 and metrics["failed_step_rate"] == 0
    assert metrics["cold_steps_per_s"] == pytest.approx(6e9 / (last_ready - report["started_ns"]))
    assert metrics["effective_steps_per_s"] == pytest.approx(
        6e9 / (last_ready - session["reset_started_ns"])
    )
    assert session["resources"]["process"]["max_rss_kib"] > 0
    assert (tmp_path / "closed-1").is_file()
    assert throughput.verify_report(output, config=config) == metrics


@pytest.mark.parametrize(
    ("mode", "validated"),
    [
        ("missing-cold", 0),
        ("foreign-proof", 0),
        ("bad-receipt", 0),
        ("other-room", 0),
        ("missing-queries", 0),
        ("outside-scene", 0),
        ("out-of-order", 0),
        ("overlapping-calls", 1),
        ("bad-resources", 6),
    ],
)
def test_bad_worker_payload_closes_without_publishing(
    config, tmp_path, monkeypatch, mode, validated
):
    monkeypatch.setattr(throughput, "_worker", _fake_worker)
    config = _mode(config, mode)
    output = tmp_path / "throughput.json"
    with pytest.raises(RuntimeError, match=f"{validated}/6 requested steps validated"):
        throughput.run_throughput(config, instances=1, steps=6, output=output)
    assert not output.exists()
    assert (tmp_path / "closed-1").is_file()
    assert (tmp_path / "step-1").exists() == (mode not in ("missing-cold", "foreign-proof"))


def test_shared_save_id_stops_both_workers_before_the_gate(config, tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "_worker", _fake_worker)
    config = _mode(config, "shared-save")
    output = tmp_path / "throughput.json"
    with pytest.raises(RuntimeError, match="share an instance, display, port, prefix, or save ID"):
        throughput.run_throughput(config, instances=2, steps=6, output=output)
    assert not output.exists()
    assert sorted(path.name for path in tmp_path.glob("closed-*")) == ["closed-1", "closed-2"]
    assert not list(tmp_path.glob("step-*"))


def test_final_admission_failure_cannot_publish(config, tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "_worker", _fake_worker)
    output = tmp_path / "throughput.json"
    with pytest.raises(RuntimeError, match=r"instance 1 close: ValueError; 6/6"):
        throughput.run_throughput(
            _mode(config, "late-admission"), instances=1, steps=6, output=output
        )
    assert not output.exists()


def test_comparison_replacement_after_worker_exit_cannot_publish(config, tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "_worker", _fake_worker)
    collect = throughput._collect

    def replace_when_done(config, *args):
        results = collect(config, *args)
        config.paths.action_report.write_bytes(b"replaced comparison after workers exited")
        return results

    monkeypatch.setattr(throughput, "_collect", replace_when_done)
    output = tmp_path / "throughput.json"
    with pytest.raises(ValueError, match="report: inconsistent evidence"):
        throughput.run_throughput(config, instances=1, steps=1, output=output)
    assert not output.exists()


def test_stalled_worker_unwinds_on_timeout(config, tmp_path, monkeypatch):
    monkeypatch.setattr(throughput, "_worker", _fake_worker)
    config = _mode(config, "stalled-step")
    times = replace(
        config.timeouts,
        step=0.02,
        x11=0.02,
        guard_poll=0.01,
        stop=0.1,
        wineserver=0.02,
    )
    output = tmp_path / "throughput.json"
    with pytest.raises(RuntimeError, match="made no progress before deadline"):
        throughput.run_throughput(
            replace(config, timeouts=times),
            instances=1,
            steps=1,
            output=output,
        )
    assert not output.exists()
    assert (tmp_path / "step-1").is_file()
    assert (tmp_path / "closed-1").is_file()


def test_strict_overlap_uses_outstanding_game_receipts():
    def session(*intervals):
        return {"steps": [dict(dispatched_ns=start, response_ns=end) for start, end in intervals]}

    assert throughput._overlap([session((1, 3), (6, 9)), session((4, 8)), session((7, 10))]) == {
        "started_ns": 7,
        "finished_ns": 8,
    }
    for candidate in (session((3, 6)), session((4, 5))):
        with pytest.raises(ValueError, match="do not strictly overlap"):
            throughput._overlap([session((1, 3), (6, 8)), candidate])


def test_seed_wraparound_and_action_signatures():
    assert [throughput._seed(0xFFFFFFFF, i) for i in range(4)] == [0xFFFFFFFF, 1, 2, 3]
    assert len({script[0] for script in throughput._SCRIPTS}) == 4
    assert all(set(script) <= set(BASE_ACTIONS) for script in throughput._SCRIPTS)


def test_bad_output_paths_fail_before_launch(config, tmp_path):
    game = config.paths.game_dir
    game.mkdir()
    existing = tmp_path / "existing"
    existing.write_text("keep")
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "absent.json")
    alias = tmp_path / "alias"
    alias.symlink_to(game, target_is_directory=True)
    params = dict(instances=1, steps=6, output=tmp_path / "run.json")
    fail = [
        {"output": existing},
        {"output": dangling},
        {"output": game / "report.json"},
        {"output": "/" + str(game / "report.json")},
        {"output": alias / "report.json"},
        {"output": config.paths.action_report},
        {"output": tmp_path / "missing-dir" / "report.json"},
        {"output": ""},
    ]
    with patch.object(throughput, "_collect") as collect:
        for overrides in fail:
            with pytest.raises((ValueError, OSError)):
                throughput.run_throughput(config, **(params | overrides))
        collect.assert_not_called()
    assert existing.read_text() == "keep"
    assert dangling.is_symlink() and not dangling.exists()


def test_rejects_private_paths_and_aliases_before_launch(config, tmp_path, monkeypatch):
    private = tmp_path / "synced" / "reports"
    private.mkdir(parents=True)
    monkeypatch.setenv("OneDrive", str(private.parent))
    alias = tmp_path / "looks-local"
    alias.symlink_to(private, target_is_directory=True)
    with patch.object(throughput, "_collect") as collect:
        for directory in (private, alias):
            with pytest.raises(ValueError, match="outside personal cloud data directories"):
                throughput.run_throughput(
                    config, instances=1, steps=1, output=directory / "run.json"
                )
        collect.assert_not_called()
    assert not list(private.iterdir())


def _synthetic_report(config, instances=4, steps=throughput.MAX_STEPS):
    start_ns = 9_000_000_000_000_000_000
    released = start_ns + 20
    finished = start_ns + 20_000
    evidence = throughput._evidence(config)
    usage = dict(max_rss_kib=5000, user_s=1.0, system_s=0.5)
    sessions = []
    scripts = throughput._SCRIPTS[:instances]
    for index, script in enumerate(scripts):
        instance = f"{index + 1:032x}"
        seed = throughput._seed(config.runtime.comparison_seed, index)
        encoded = game_seed(seed)
        episode = _episode(
            tuple(islice(cycle(script), steps)),
            instance,
            0,
            config.display.pause_renders,
            index + 1,
        )
        episode["start"]["seed"] = episode["admission"]["seed"] = encoded
        ready = start_ns + 10
        rows = episode.pop("rows")
        episode["ready_ns"] = ready
        for index_in_script, row in enumerate(rows):
            called = released + 10 + 10 * index_in_script
            row["state"]["seed"] = encoded
            row.update(
                source_ready_ns=ready,
                called_ns=called,
                selected_ns=called + 1,
                dispatched_ns=called + 2,
                response_ns=called + 3,
                ready_ns=called + 4,
                returned_ns=called + 5,
            )
            ready = row["ready_ns"]
        sessions.append(
            dict(
                **episode,
                instance=instance,
                isolation=dict(
                    display=f":{index}",
                    port=10000 + index,
                    prefix=f"isaacvision-{index}",
                    save_id=f"{index + 1:064x}",
                ),
                seed=seed,
                opened_ns=start_ns + 1,
                opened_ready_ns=start_ns + 2,
                reset_started_ns=start_ns + 3,
                reset_finished_ns=start_ns + 11,
                evidence=evidence.copy(),
                gate_seen_ns=released + 1,
                closed_ns=ready + 2,
                resources=dict(process=usage, waited_children=usage),
                steps=rows,
            )
        )
    return dict(
        **throughput._settings(config),
        evidence=evidence,
        started_ns=start_ns,
        released_ns=released,
        finished_ns=finished,
        instances=instances,
        steps_per_instance=steps,
        script_cycle=[list(script) for script in scripts],
        coordinator_resources=usage,
        strict_dispatch_overlap=throughput._overlap(sessions) if instances > 1 else None,
        metrics=throughput._metrics(sessions, start_ns, finished, steps),
        sessions=sessions,
    )


def test_four_complete_240_step_receipts_fit_in_four_mib(config, tmp_path):
    report = _synthetic_report(config)
    assert throughput.check_throughput(report, config)["validated_steps"] == 960
    output = tmp_path / "maximum-throughput.json"
    throughput._publish(output, report)
    assert output.stat().st_size < verify.MAX_REPORT_BYTES


def test_offline_recomputes_receipts_metadata_and_metrics(config):
    report = _synthetic_report(config, instances=2, steps=4)
    session = report["sessions"][1]
    receipt = session["steps"][1]
    for target, key, changed in (
        (report, "training_eligible", True),
        (report, "game", "v1.7.9a.J834"),
        (report, "steps_per_instance", 3),
        (report, "strict_dispatch_overlap", None),
        (report["metrics"], "effective_steps_per_s", 1.0),
        (report["evidence"], "sources", {"synthetic": "e" * 64}),
        (session["evidence"], "runtime_identity", {"machine": "x86_64"}),
        (session, "seed", 7),
        (session["cold_start"], "save_id", "b" * 64),
        (session["admission"], "instance", "b" * 32),
        (receipt["state"], "bombs", None),
        (receipt["state"], "input_tick", 0),
        (receipt, "received", 256),
        (receipt, "dispatched_ns", 0),
        (receipt, "called_ns", session["steps"][0]["returned_ns"] - 1),
    ):
        with patch.dict(target, {key: changed}), pytest.raises(ValueError):
            throughput.check_throughput(report, config)
    with (
        patch.dict(session["isolation"], port=report["sessions"][0]["isolation"]["port"]),
        pytest.raises(
            ValueError, match="workers share an instance, display, port, prefix, or save ID"
        ),
    ):
        throughput.check_throughput(report, config)
    config.paths.action_report.write_bytes(b"new comparison bytes")
    with pytest.raises(ValueError, match="inconsistent evidence"):
        throughput.check_throughput(report, config)


def test_cli_validates_workload_arguments_before_loading():
    complete = ["--instances=1", "--steps=1", "--output=throughput.json"]
    with patch.object(throughput, "load_config") as load:
        for missing in range(len(complete)):
            with pytest.raises(SystemExit) as exc:
                throughput.main(complete[:missing] + complete[missing + 1 :])
            assert exc.value.code == 2
        for invalid in ("--instances=3", "--steps=0", f"--steps={throughput.MAX_STEPS + 1}"):
            with pytest.raises(SystemExit) as exc:
                throughput.main([*complete, invalid])
            assert exc.value.code == 2
        load.assert_not_called()

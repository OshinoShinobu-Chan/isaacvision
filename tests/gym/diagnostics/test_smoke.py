"""Exercise local smoke checks with synthetic evidence instead of a game."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.diagnostics import smoke, throughput, timing, verify
from tests.gym.diagnostics.test_throughput import (
    _SOURCES,
    _fake_runtime,
    _fake_sources,
    _synthetic_report,
)
from tests.gym.diagnostics.test_timing import _install_fake
from tests.gym.diagnostics.test_verify import _BASELINE, _report


@pytest.fixture
def config(tmp_path):
    defaults = load_config(DEFAULT_CONFIG)
    return replace(
        defaults,
        admission=replace(
            defaults.admission,
            baseline_file=tmp_path / "baseline.dat",
            baseline_sha256=_BASELINE,
        ),
        display=replace(defaults.display, width=32, height=32),
        paths=replace(
            defaults.paths,
            game_dir=tmp_path / "game",
            action_report=tmp_path / "actions.json",
        ),
    )


@pytest.fixture
def timing_game(config, monkeypatch):
    return _install_fake(monkeypatch, config)


@pytest.fixture
def synthetic_throughput(config, monkeypatch):
    for module in (throughput, verify):
        monkeypatch.setattr(module, "runtime_identity", _fake_runtime)
        monkeypatch.setattr(module, "source_hashes", _fake_sources)
    comparison = _report(config.display.pause_renders)
    for control in ("mod", "keyboard"):
        comparison[control]["metadata"].update(
            verify.render_settings(config), sources=_SOURCES.copy()
        )
    config.paths.action_report.write_text(json.dumps(comparison), encoding="utf-8")
    return _synthetic_report(config, instances=2, steps=20)


def _publish_synthetic_run(monkeypatch, report):
    def publish(config, *, instances, steps, output):
        output.write_text(json.dumps(report), encoding="utf-8")
        return output

    run = Mock(side_effect=publish)
    monkeypatch.setattr(throughput, "run_throughput", run)
    return run


def test_checks_share_a_directory(config, tmp_path, monkeypatch, timing_game, synthetic_throughput):
    game, events = timing_game
    run = _publish_synthetic_run(monkeypatch, synthetic_throughput)
    output = tmp_path / "smoke"
    output.mkdir(mode=0o700)

    assert smoke.check_timing(config, output) == {
        "requested_steps": 116,
        "gameplay_unique_pairs": 112,
        "escape_steps": 4,
        "replay_rgb_frames": 6,
    }
    assert len(game.actions) == 116 and events == ["action_gate", "enter", "close"]
    assert smoke.replay.metadata(output / "timing-replay")["hide_minimap"] is True
    assert smoke.check_throughput(config, output) == {
        "instances": 2,
        "requested_steps": 40,
        "validated_steps": 40,
        "strict_overlap": True,
    }
    run.assert_called_once_with(config, instances=2, steps=20, output=output / "throughput.json")
    assert {path.name for path in output.iterdir()} == {
        "timing.json",
        "timing-replay",
        "throughput.json",
    }


def test_timing_failed_run_leaves_report(config, tmp_path, monkeypatch):
    game, events = _install_fake(monkeypatch, config, defect="disconnect")
    with pytest.raises(ValueError, match="timing run failed"):
        smoke.check_timing(config, tmp_path)
    assert events == ["action_gate", "enter", "close"] and len(game.actions) == 1
    assert (tmp_path / "timing.json").is_file()
    assert not (tmp_path / "timing-replay").exists()


def test_timing_rejects_a_replay_from_another_minimap_mode(config, tmp_path, monkeypatch):
    hidden = config.with_minimap(True)
    _install_fake(monkeypatch, hidden)
    original = timing._write_replay

    def wrong_display(path, config, clips, manifest):
        return original(path, config.with_minimap(False), clips, manifest)

    monkeypatch.setattr(timing, "_write_replay", wrong_display)
    with pytest.raises(ValueError, match="timing replay reread failed: .*hide_minimap"):
        smoke.check_timing(hidden, tmp_path)


def test_replay_with_valid_digests_cannot_reverse_two_steps(
    config, tmp_path, monkeypatch, timing_game
):
    original = timing._write_replay

    def reverse_steps(path, config, clips, manifest):
        clip = clips["scripted"]
        clip[1], clip[2] = clip[2], clip[1]
        return original(path, config, clips, manifest)

    monkeypatch.setattr(timing, "_write_replay", reverse_steps)
    with pytest.raises(ValueError, match="timing replay reread failed"):
        smoke.check_timing(config, tmp_path)
    assert json.loads((tmp_path / "timing.json").read_text())["replay"]["verified"]


@pytest.mark.parametrize(
    "defect", ["gameplay", "escape", "replay", "binding", "receipt", "missing", "groups", "failure"]
)
def test_timing_checks_published_evidence(config, tmp_path, monkeypatch, timing_game, defect):
    run = timing.run_timing

    def alter_after_run(config, *, steps, output, replay):
        assert run(config, steps=steps, output=output, replay=replay)
        report = json.loads(output.read_text(encoding="utf-8"))
        if defect == "gameplay":
            report["gameplay"]["unique_pairs"] -= 1
        elif defect == "escape":
            report["by_group"]["escape"]["validated"] -= 1
        elif defect == "binding":
            report["evidence"]["comparison_sha256"] = "0" * 64
        elif defect == "receipt":
            report["episodes"][1]["attempts"][2]["receipt"]["received"] ^= 1
        elif defect == "missing":
            report["episodes"][0]["attempts"].pop()
        elif defect == "groups":
            report["replay"]["groups"][0]["segment"] = "other"
        elif defect == "failure":
            report["failures"].append({"phase": "step_validation"})
        else:
            image = next((replay / "rgb").glob("*.png"))
            image.write_bytes(b"corrupt")
        output.write_text(json.dumps(report), encoding="utf-8")
        return True

    monkeypatch.setattr(timing, "run_timing", alter_after_run)
    match = {
        "gameplay": "timing gameplay: expected unique_pairs",
        "escape": "timing Esc group: expected validated",
        "replay": "timing replay reread failed",
        "binding": "inconsistent evidence",
        "receipt": "inconsistent received",
        "missing": "incomplete attempts",
        "groups": "inconsistent groups",
        "failure": "inconsistent failures",
    }
    with pytest.raises(ValueError, match=match[defect]):
        smoke.check_timing(config, tmp_path)
    assert timing_game[1] == ["action_gate", "enter", "close"]


@pytest.mark.parametrize("defect", ["missing_overlap", "bad_metrics", "wrong_workload"])
def test_throughput_checks_published_evidence(
    config, tmp_path, monkeypatch, synthetic_throughput, defect
):
    report = synthetic_throughput
    if defect == "missing_overlap":
        report["strict_dispatch_overlap"] = None
    elif defect == "bad_metrics":
        report["metrics"]["effective_steps_per_s"] *= 2
    else:
        report = _synthetic_report(config, instances=4, steps=10)
    run = _publish_synthetic_run(monkeypatch, report)
    match = {
        "missing_overlap": "verification failed: .*strict_dispatch_overlap",
        "bad_metrics": "verification failed: .*metrics",
        "wrong_workload": "throughput.json: expected instances to be 2",
    }
    with pytest.raises(ValueError, match=match[defect]):
        smoke.check_throughput(config, tmp_path)
    output = tmp_path / "throughput.json"
    run.assert_called_once_with(config, instances=2, steps=20, output=output)
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_throughput_worker_failure_is_not_retried(config, tmp_path, monkeypatch):
    run = Mock(side_effect=RuntimeError("instance 2 step 10: TimeoutError"))
    monkeypatch.setattr(throughput, "run_throughput", run)

    with pytest.raises(ValueError, match="throughput run failed: instance 2 step 10"):
        smoke.check_throughput(config, tmp_path)
    output = tmp_path / "throughput.json"
    run.assert_called_once_with(config, instances=2, steps=20, output=output)
    assert not output.exists()

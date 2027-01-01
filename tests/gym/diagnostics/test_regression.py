"""Exercise the local regression coordinator without private data or a game."""

import json
import signal
import stat
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest

from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.diagnostics import regression, verify
from tests.gym.diagnostics.test_verify import _BASELINE, _RUNTIME, _report


@pytest.fixture
def config(tmp_path):
    default = load_config(DEFAULT_CONFIG)
    paths = replace(
        default.paths,
        game_dir=tmp_path / "game",
        action_report=tmp_path / "diagnostics" / "existing.json",
        temp_dir=tmp_path / "instances",
    )
    admission = replace(
        default.admission, baseline_file=tmp_path / "baseline.dat", baseline_sha256=_BASELINE
    )
    return replace(default, paths=paths, admission=admission)


def test_private_workspace_is_exclusive_and_never_reuses_reports(config):
    with regression._workspace(config) as first:
        assert first.parent == config.paths.action_report.parent
        assert stat.S_IMODE(first.stat().st_mode) == 0o700
        config.paths.action_report.write_bytes(b"unrelated")
        (first / "summary.json").write_bytes(b"previous")
        with pytest.raises(RuntimeError, match="already running"), regression._workspace(config):
            pytest.fail("concurrent invocations sharing an instance directory")
    with regression._workspace(config) as second:
        assert first != second and not list(second.iterdir())
    assert config.paths.action_report.read_bytes() == b"unrelated"
    assert (first / "summary.json").read_bytes() == b"previous"
    assert not list(config.paths.temp_dir.iterdir())


@pytest.mark.parametrize("target", ["temp_dir", "action_report"])
def test_rejects_redirected_workspaces(config, tmp_path, target):
    other = tmp_path / "other"
    other.mkdir()
    path = getattr(config.paths, target)
    if target == "action_report":
        path = path.parent
    path.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="real directories"), regression._workspace(config):
        pytest.fail("redirected workspace")
    assert not list(other.iterdir())


def test_existing_instance_is_never_touched(config):
    existing = config.paths.temp_dir / "isaacvision-unrelated"
    existing.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="in use"), regression._workspace(config):
        pytest.fail("existing instance")
    assert existing.is_dir()
    assert not config.paths.action_report.parent.exists()


@pytest.mark.parametrize("flag", ["CI", "GITHUB_ACTIONS"])
def test_ci_cannot_load_live_settings(monkeypatch, flag):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv(flag, "true")
    read = Mock(side_effect=AssertionError("read local configuration"))
    monkeypatch.setattr(regression, "load_config", read)
    with pytest.raises(SystemExit) as error:
        regression.main(["--config", "private.toml"])
    assert error.value.code != 0
    read.assert_not_called()


@pytest.mark.parametrize("invalid", [False, True])
def test_reopen_and_validate_both_complete_action_traces(config, tmp_path, monkeypatch, invalid):
    config = config.with_minimap(False)
    config = regression._profile(config, (854, 480), tmp_path)
    monkeypatch.setattr(verify, "source_hashes", lambda cfg: {"current": "0123"})
    monkeypatch.setattr(verify, "runtime_identity", lambda cfg: _RUNTIME)

    def publish(cfg):
        report = _report(cfg.display.pause_renders)
        if invalid:
            report["keyboard"]["episodes"][3]["rows"][1]["received"] ^= 1
        regression._publish(cfg.paths.action_report, report)
        return cfg.paths.action_report

    monkeypatch.setattr(regression, "run_comparison", publish)
    if invalid:
        with pytest.raises(ValueError, match="keyboard episode 4 step 2: inconsistent received"):
            regression._check_actions(config)
    else:
        expected = dict(episodes=78, steps=1465, actions=721)
        assert regression._check_actions(config) == {"mod": expected, "keyboard": expected}


def test_profile_preserves_minimap_mode(config, tmp_path):
    hidden = replace(config, display=replace(config.display, hide_minimap=True))
    profile = regression._profile(hidden, (854, 480), tmp_path)
    assert profile.display.hide_minimap is True
    assert profile.display.size == (854, 480)


@pytest.fixture
def stages(monkeypatch, config):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(regression, "load_config", lambda path: config)
    monkeypatch.setattr(regression, "require_support", lambda: None)
    monkeypatch.setattr(regression, "_pinned_save", lambda cfg: nullcontext())
    events = []

    def check(name, cfg, directory):
        assert cfg.paths.action_report.parent == directory
        assert cfg.paths.action_report != config.paths.action_report
        assert cfg.admission == config.admission
        events.append((name, cfg.display.size))
        if name == "actions":
            cfg.paths.action_report.write_text("new report")
        else:
            assert cfg.paths.action_report.read_text() == "new report"
        return {"ok": True}

    monkeypatch.setattr(regression, "_host_ready", lambda path: events.append("ready"))
    monkeypatch.setattr(
        regression,
        "_check_actions",
        lambda cfg: check("actions", cfg, cfg.paths.action_report.parent),
    )
    monkeypatch.setattr(regression, "check_timing", lambda *args: check("timing", *args))
    monkeypatch.setattr(regression, "check_throughput", lambda *args: check("throughput", *args))
    return events


def _summary(config):
    (path,) = config.paths.action_report.parent.glob("regression-*/summary.json")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    raw = path.read_text()
    assert str(config.paths.game_dir.parent) not in raw and _BASELINE not in raw
    return json.loads(raw)


def test_all_cases_run_once_and_use_the_new_480p_report(config, stages):
    assert regression.main([]) == 0
    assert stages[::2] == ["ready"] * 5
    assert stages[1::2] == [
        ("actions", (640, 360)),
        ("actions", (854, 480)),
        ("actions", (1280, 720)),
        ("timing", (854, 480)),
        ("throughput", (854, 480)),
    ]
    result = _summary(config)
    assert result["passed"] is True and result["training_eligible"] is False
    assert result["hide_minimap"] is config.display.hide_minimap
    assert result["stage"] == "complete" and len(result["cases"]) == 5
    assert not config.paths.action_report.exists()


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, TimeoutError])
def test_stop_at_first_failure_and_preserve_evidence(monkeypatch, config, stages, error):
    failed = Mock(side_effect=error("sensitive failure text"))
    monkeypatch.setattr(regression, "check_timing", failed)
    assert regression.main([]) != 0
    failed.assert_called_once()
    assert len(stages) == 7
    result = _summary(config)
    assert not result["passed"] and result["stage"] == "timing"
    assert result["hide_minimap"] is config.display.hide_minimap
    assert result["error_type"] == error.__name__ and "sensitive" not in str(result)
    assert list(result["cases"]) == ["actions-640x360", "actions-854x480", "actions-1280x720"]
    assert len(list(config.paths.action_report.parent.glob("regression-*/actions-*.json"))) == 3


def test_startup_notes_reach_local_stderr_but_not_the_summary(monkeypatch, config, stages, capsys):
    error = TimeoutError("no 854x480 game client")
    error.add_note("wine.log: startup detail\x1b[2J")
    error.add_note("log.txt: private game detail")
    check = Mock(side_effect=[{"ok": True}, error])
    monkeypatch.setattr(regression, "_check_actions", check)
    assert regression.main([]) == 1
    assert check.call_count == 2
    console = capsys.readouterr().err
    assert "no 854x480 game client" in console
    assert "wine.log: startup detail" in console and "log.txt: private game detail" in console
    assert "\x1b" not in console
    result = _summary(config)
    assert result["stage"] == "actions-854x480" and result["error_type"] == "TimeoutError"
    assert result["hide_minimap"] is config.display.hide_minimap
    assert "detail" not in str(result)


def test_success_requires_cleanup_and_an_unchanged_baseline(monkeypatch, config, stages):
    @contextmanager
    def changed(_config):
        yield
        raise ValueError("the baseline changed")

    monkeypatch.setattr(regression, "_pinned_save", changed)
    assert regression.main([]) != 0
    result = _summary(config)
    assert not result["passed"] and result["stage"] == "cleanup"
    assert len(result["cases"]) == 5


def test_missing_baseline_prevents_all_games(monkeypatch, config, stages):
    from isaacvision.gym.env.launch import _pinned_save

    monkeypatch.setattr(regression, "_pinned_save", _pinned_save)
    assert regression.main([]) != 0
    assert not stages
    result = _summary(config)
    assert not result["passed"] and result["stage"] == "preflight"


def test_abandoned_instance_is_a_failure_even_after_success(monkeypatch, config, stages):
    def leak(cfg):
        (cfg.paths.temp_dir / "isaacvision-residue").mkdir()
        return {"ok": True}

    monkeypatch.setattr(regression, "_check_actions", leak)
    assert regression.main([]) != 0
    assert stages == ["ready"]
    result = _summary(config)
    assert not result["passed"] and not result["cases"]
    assert (config.paths.temp_dir / "isaacvision-residue").exists()


def test_deadline_unwinds_and_restores_the_signal_handler():
    previous = signal.getsignal(signal.SIGALRM)
    with pytest.raises(TimeoutError, match="60s time limit"), regression._deadline(60):
        signal.raise_signal(signal.SIGALRM)
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.alarm(0) == 0


@pytest.mark.parametrize(
    "gib, disk_gib, gpu, expected",
    [
        (32, 24, b"", None),
        (31, 24, b"", "available memory"),
        (32, 23, b"", "free disk"),
        (32, 24, b"123\n", "GPU compute process"),
    ],
)
def test_host_checks_fail_closed_before_allocating_games(
    tmp_path, monkeypatch, gib, disk_gib, gpu, expected
):
    monkeypatch.setattr(regression.Path, "read_text", lambda _: f"MemAvailable: {gib * 2**20} kB")
    monkeypatch.setattr(regression.shutil, "disk_usage", lambda _: Mock(free=disk_gib * 2**30))
    monkeypatch.setattr(regression.shutil, "which", lambda _: "nvidia-smi")
    probe = Mock(return_value=Mock(stdout=gpu))
    monkeypatch.setattr(regression.subprocess, "run", probe)
    if expected:
        with pytest.raises(RuntimeError, match=expected):
            regression._host_ready(tmp_path)
    else:
        regression._host_ready(tmp_path)
        assert probe.call_count == 1 and probe.call_args.kwargs["timeout"] > 0

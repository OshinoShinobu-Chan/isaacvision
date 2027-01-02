"""Exercise the one-shot check runner with local substitutes for its stages."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock
from xml.etree import ElementTree

import pytest

from tools import check

_REPO = Path(__file__).resolve().parents[2]
_PYTEST = [sys.executable, "-m", "pytest", "-c", "pyproject.toml", "-p", "tools.check", "tests"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "_ROOT", tmp_path)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    return tmp_path


@pytest.fixture
def run_stage(monkeypatch):
    stage = Mock(return_value=0)
    monkeypatch.setattr(check, "_run_stage", stage)
    return stage


@pytest.mark.parametrize("name, value", [("CI", ""), ("GITHUB_ACTIONS", "false")])
def test_ci_requires_explicit_offline_before_snapshot(project, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    snapshot = Mock()
    monkeypatch.setattr(check, "_snapshot", snapshot)

    for args in ([], ["--config", "private.toml"], ["--offline", "--config", "private.toml"]):
        with pytest.raises(SystemExit) as error:
            check.main(args)
        assert error.value.code == 2

    snapshot.assert_not_called()


def test_offline_checks_code_and_tests_without_privately_configured_inputs(
    project, monkeypatch, run_stage, capsys
):
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--junitxml=pytest.xml")
    snapshot = Mock(wraps=check._snapshot)
    monkeypatch.setattr(check, "_snapshot", snapshot)
    (project / "isaacvision.local.toml").symlink_to(project / "private" / "config.toml")

    assert check.main(["--offline"]) == 0

    assert [call.args[0] for call in run_stage.call_args_list] == [
        [sys.executable, "-m", "ruff", "check"],
        [sys.executable, "-m", "ruff", "format", "--check"],
        [sys.executable, "-m", "ty", "check"],
        ["sh", "-n", "tools/wine-arm64"],
        [*_PYTEST, "-m", "not local_kernel"],
    ]
    assert [call.args for call in snapshot.call_args_list] == [(project, None)] * 6
    assert not any(call.kwargs["live"] for call in run_stage.call_args_list)
    assert "PASS: Offline checks passed." in capsys.readouterr().out


@pytest.mark.parametrize(
    "flag", ["-k one_case", "--ignore=tests/gym/env", "--version", "-p no:tools.check"]
)
def test_external_pytest_options_cannot_silently_reduce_checks(
    project, monkeypatch, run_stage, capsys, flag
):
    monkeypatch.setenv("PYTEST_ADDOPTS", flag)
    assert check.main([]) != 0
    assert "PYTEST_ADDOPTS" in capsys.readouterr().err
    run_stage.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True])
def test_full_mode_leaves_live_config_validation_to_regression(
    project, monkeypatch, run_stage, capsys, explicit
):
    monkeypatch.chdir(project)
    args = ["--config", "custom.toml"] if explicit else []

    assert check.main(args) == 0

    pytest_command = run_stage.call_args_list[-2].args[0]
    regression_command = run_stage.call_args.args[0]
    assert pytest_command == _PYTEST
    expected = [sys.executable, "-m", "isaacvision.gym.diagnostics.regression"]
    if explicit:
        expected += ["--config", str(project / "custom.toml")]
    assert regression_command == expected
    assert [call.kwargs["live"] for call in run_stage.call_args_list] == [False] * 5 + [True]
    assert "PASS: Full local checks passed." in capsys.readouterr().out


def test_type_errors_stop_before_tests_and_live_regression(project, run_stage, capsys):
    run_stage.side_effect = [0, 0, 1]

    assert check.main([]) == 1
    assert run_stage.call_args.args[0] == [sys.executable, "-m", "ty", "check"]
    assert "stopped at Static types" in capsys.readouterr().err


@pytest.mark.parametrize("status", [1, 5, -signal.SIGTERM])
def test_offline_failure_stops_before_regression(project, run_stage, capsys, status):
    run_stage.side_effect = [0, 0, 0, 0, status]

    assert check.main([]) == (status if status > 0 else 128 - status)

    assert run_stage.call_args.args[0] == _PYTEST
    captured = capsys.readouterr()
    assert "stopped at Pytest" in captured.err
    assert "PASS:" not in captured.out


@pytest.mark.parametrize(
    "input_path",
    [
        "isaacvision/gym/env/core.py",
        "isaacvision/gym/_paths.py",
        "isaacvision/gym/mod/main.lua",
        "isaacvision/gym/mod/metadata.xml",
        "tests/gym/env/test_core.py",
        "isaacvision.toml",
        "uv.lock",
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
    ],
)
def test_edit_during_run_makes_success_stale(project, run_stage, capsys, input_path):
    target = project / input_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("before")

    def edit_input(command, *_args, **_kwargs):
        if command[:3] == _PYTEST[:3]:
            target.write_text("after")
        return 0

    run_stage.side_effect = edit_input

    assert check.main(["--offline"]) != 0

    assert run_stage.call_args.args[0] == [*_PYTEST, "-m", "not local_kernel"]
    captured = capsys.readouterr()
    assert "STALE:" in captured.err
    assert "PASS:" not in captured.out


def test_snapshot_excludes_cache_runtime_data_and_symlink_targets(project):
    private = project / "runs" / "game"
    private.mkdir(parents=True)
    (private / "game.exe").write_text("private")
    docs = project / "docs"
    docs.mkdir()
    (docs / "outside").symlink_to(private, target_is_directory=True)
    (docs / "isaacvision.local.toml").write_text("private")
    before = check._snapshot(project, None)

    (private / "game.exe").write_text("untracked change")
    (docs / "isaacvision.local.toml").write_text("untracked change")
    (docs / "__pycache__").mkdir()
    (docs / "__pycache__" / "example.pyc").write_text("generated")

    assert check._snapshot(project, None) == before
    assert set(before) == {Path("docs/outside")}


def test_snapshot_can_include_an_explicit_local_override(project):
    override = project / "custom.toml"
    before = check._snapshot(project, override)

    override.write_text("local settings")

    assert check._snapshot(project, override) != before
    assert check._snapshot(project, None) == before


def test_local_config_changes_via_symlink_do_not_pass(project):
    target = project / "custom.toml"
    target.write_text("before")
    link = project / "isaacvision.local.toml"
    link.symlink_to(target)
    before = check._snapshot(project, link)
    target.write_text("after")
    assert check._snapshot(project, link) != before


def test_inputs_changed_by_pytest_block_live_tests(project, run_stage):
    def edit(command, *_args, **_kwargs):
        if command == _PYTEST:
            (project / "isaacvision.local.toml").write_text("# changed during the suite")
        return 0

    run_stage.side_effect = edit
    assert check.main([]) != 0
    assert run_stage.call_args.args[0] == _PYTEST


def test_stage_deadline_stops_its_own_process_group(monkeypatch):
    child = MagicMock(pid=335)
    child.__enter__.return_value = child
    child.wait.side_effect = [
        subprocess.TimeoutExpired("test", 0.2),
        subprocess.TimeoutExpired("test", 55),
        0,
    ]
    monkeypatch.setattr(check.subprocess, "Popen", Mock(return_value=child))
    killpg = Mock()
    monkeypatch.setattr(check.os, "killpg", killpg)
    monkeypatch.setattr(check, "monotonic", Mock(side_effect=[0, check._STAGE_LIMIT_SECONDS]))
    assert check._run_stage(["example"], lambda: None) == 124
    assert killpg.call_args_list[0].args == (335, signal.SIGINT)
    assert killpg.call_args_list[-1].args == (335, signal.SIGKILL)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupted_stage_signals_its_group_and_allows_cleanup(monkeypatch, signum):
    child = MagicMock(pid=123)
    child.__enter__.return_value = child
    child.wait.side_effect = [subprocess.TimeoutExpired("test", 0.2), 0, 0]
    popen = Mock(return_value=child)
    killpg = Mock()
    monkeypatch.setattr(check.subprocess, "Popen", popen)
    monkeypatch.setattr(check.os, "killpg", killpg)
    pending_signal = Mock(side_effect=[None, signum])

    assert check._run_stage(["example"], pending_signal) == 128 + signum

    assert popen.call_args.kwargs["start_new_session"]
    killpg.assert_called_once_with(123, signal.SIGINT)
    assert child.wait.call_args_list[1].kwargs["timeout"] > 0


def test_live_stage_unwinds_workers_that_ignore_sigint(tmp_path):
    # Run a stand-in coordinator in a separate Python process; no Wine or local settings.
    worker = """
import signal
from pathlib import Path
signal.signal(signal.SIGINT, signal.SIG_IGN)
def stop(*_):
    Path("closed").touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
signal.alarm(5)
Path("ready").touch()
signal.pause()
"""
    (tmp_path / "worker.py").write_text(worker)
    driver = """
import signal, sys
from pathlib import Path
from tools import check
check._ROOT = Path(sys.argv[1])
check._CLEANUP_GRACE_SECONDS = 1
def stop():
    return signal.SIGTERM if (check._ROOT / "ready").exists() else None
sys.exit(check._run_stage([sys.executable, "-m", "worker"], stop, live=True))
"""
    run = subprocess.run([sys.executable, "-c", driver, str(tmp_path)], cwd=_REPO, timeout=10)
    assert run.returncode == 143 and (tmp_path / "closed").is_file()


def test_live_stage_reaps_exited_helpers_before_the_coordinator_finishes(tmp_path):
    # The intermediate parent leaves an exited process in another session.
    # A pidfd reports HUP only once the process has been reaped.
    launcher = """
import os
pid = os.fork()
if not pid:
    os.setsid()
    os._exit(0)
print(pid, flush=True)
os._exit(0)
"""
    coordinator = """
import os, select, subprocess, sys
pid = int(subprocess.check_output([sys.executable, "-c", sys.argv[1]]))
try:
    fd = os.pidfd_open(pid)
except ProcessLookupError:
    pass
else:
    poller = select.poll()
    poller.register(fd, select.POLLHUP)
    assert poller.poll(2500) == [(fd, select.POLLHUP)], "unreaped helper between cases"
    os.close(fd)
sys.exit(17)
"""
    driver = """
import sys
from pathlib import Path
from tools import check
check._ROOT = Path(sys.argv[1])
sys.exit(check._run_stage([sys.executable, "-c", *sys.argv[2:]], lambda: None, live=True))
"""
    run = subprocess.run(
        [sys.executable, "-c", driver, str(tmp_path), coordinator, launcher],
        cwd=_REPO,
        timeout=10,
    )
    assert run.returncode == 17


def test_orphaned_separate_session_is_cleaned_up_and_prevents_success(tmp_path):
    worker = """
import signal
from pathlib import Path
def stop(*_):
    Path("detached-closed").touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
signal.alarm(6)
print("ready", flush=True)
signal.pause()
"""
    (tmp_path / "worker.py").write_text(worker)
    # The stand-in parent exits successfully without waiting for its detached child.
    parent = """
import subprocess, sys
child = subprocess.Popen([sys.executable, "-m", "worker"], start_new_session=True,
                         stdout=subprocess.PIPE, text=True)
assert child.stdout.readline().strip() == "ready"
"""
    driver = """
import sys
from pathlib import Path
from tools import check
check._ROOT = Path(sys.argv[1])
try:
    check._run_stage([sys.executable, "-c", sys.argv[2]], lambda: None, live=True)
except OSError as exc:
    if "detached" in str(exc):
        raise SystemExit(0)
    raise
raise SystemExit(1)
"""
    run = subprocess.run(
        [sys.executable, "-c", driver, str(tmp_path), parent], cwd=_REPO, timeout=12
    )
    assert run.returncode == 0 and (tmp_path / "detached-closed").is_file()


@pytest.mark.parametrize(
    "test_source, extra_args, expected_code",
    [
        ("def test_example(): pass\n", [], 0),
        ("def test_example(): assert False\n", [], 1),
        ("# Nothing to collect\n", [], 5),
        ("def test_example(): pass\n", ["--collect-only"], 1),
        ("def test_one(): pass\ndef test_two(): pass\n", ["-k", "test_one"], 1),
        ("import pytest\ndef test_example(): pytest.skip('example')\n", [], 1),
        ("import pytest\npytest.skip('example', allow_module_level=True)\n", [], 5),
        ("import pytest\n@pytest.mark.xfail\ndef test_example(): assert False\n", [], 1),
        ("import pytest\n@pytest.mark.xfail(strict=False)\ndef test_example(): pass\n", [], 1),
        ("def test_example(): pass\n", ["--runxfail"], 4),
        ("def test_example(): pass\n", ["--ignore=tests/gym/env"], 4),
        ("def test_example(): pass\n", ["--ignore-glob=tests/gym/bridge/*"], 4),
        (
            "import pytest\n"
            "@pytest.mark.local_kernel\ndef test_kernel(): assert False\n"
            "def test_example(): pass\n",
            ["-m", "not local_kernel"],
            0,
        ),
    ],
)
def test_pytest_plugin_requires_passing_tests_and_keeps_junit(
    tmp_path, test_source, extra_args, expected_code
):
    tests = tmp_path / "test_sample.py"
    tests.write_text(test_source)
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\nmarkers = local_kernel: requires a local kernel feature\n")
    report = tmp_path / "pytest.xml"
    env = dict(
        os.environ, PYTEST_ADDOPTS=f"--junitxml={report}", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-p",
            "tools.check",
            "-p",
            "no:cacheprovider",
            "-c",
            str(config),
            *extra_args,
            str(tests),
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == expected_code, result.stdout + result.stderr
    if expected_code == 0:
        suite = ElementTree.parse(report).find("testsuite")
        assert suite is not None and suite.get("tests") == "1"

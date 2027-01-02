"""Protect the scopes of action, teacher and training receipts independently."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.diagnostics import verify
from isaacvision.gym.diagnostics.verify import source_hashes
from isaacvision.pretrain.runtime import sources
from isaacvision.pretrain.scenario import recipe as recipe_parser
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher import handoff, qualification
from tests.gym.diagnostics.test_verify import _BASELINE, _RUNTIME, _report


def test_teacher_binding_includes_public_history_and_goal_parsing():
    teacher = sources.teacher_sources()
    for function in (handoff.advance, recipe_parser.goal_parts):
        key = function.__module__.replace(".", "/") + ".py"
        assert key in teacher
        assert teacher[key] == sha256((DEFAULT_CONFIG.parent / key).read_bytes()).hexdigest()


def test_teacher_binding_includes_the_environment_and_the_entire_scoring_path(
    tmp_path, monkeypatch
):
    config = load_config(DEFAULT_CONFIG)
    core, report = tmp_path / "core.dll", tmp_path / "actions.json"
    core.write_bytes(b"synthetic socket")
    config = replace(
        config,
        paths=replace(config.paths, luasocket=core, action_report=report),
        admission=replace(config.admission, baseline_sha256=_BASELINE),
    )
    recipe = load_recipe(config.pretrain.recipe)
    actions = source_hashes(config)
    comparison = _report(config.display.pause_renders)
    for control in ("mod", "keyboard"):
        comparison[control]["metadata"].update(verify.render_settings(config), sources=actions)
    data = json.dumps(comparison, separators=(",", ":")).encode()
    report.write_bytes(data)

    def runtime_at_verification(cfg):
        # A later open would bind a different, unchecked report to these teachers.
        report.write_bytes(b"changed after read")
        return _RUNTIME

    monkeypatch.setattr(verify, "runtime_identity", runtime_at_verification)
    binding = qualification.bindings(config, recipe, schedule(recipe, config.pretrain))
    teacher = binding["code"]
    assert actions.items() < teacher.items()
    assert binding["actions"] == sha256(data).hexdigest()
    execution = sources.execution_sources(teacher)
    assert "gym/diagnostics/regression.py" not in execution
    assert "socket/core.dll" not in execution  # Bound by the action report, outside the package.
    assert all(
        execution[name.removeprefix("isaacvision/")] == value
        for name, value in teacher.items()
        if name.startswith("isaacvision/")
    )
    for name in (
        "config/project.py",
        "models/worldtoken/actions.py",
        "models/worldtoken/goals.py",
        "pretrain/config/settings.py",
        "pretrain/data/quota.py",
        "pretrain/observation/verify.py",
        "pretrain/pipeline/preflight.py",
        "pretrain/runtime/processes.py",
        "pretrain/scenario/permissions.py",
        "pretrain/scenario/schedule.py",
        "pretrain/teacher/qualification.py",
        "pretrain/teacher/rollout.py",
        "pretrain/evaluation/replay.py",
        "pretrain/evaluation/summary.py",
    ):
        key = f"isaacvision/{name}"
        assert key not in actions
        assert teacher[key] == sha256((DEFAULT_CONFIG.parent / key).read_bytes()).hexdigest()
    assert all(not Path(key).is_absolute() for key in teacher)
    assert not any("/training/" in key or "/dashboard/" in key for key in teacher)


def test_pretraining_binding_tracks_only_its_own_model_stage_and_resources(tmp_path, monkeypatch):
    teacher = sources.teacher_sources()
    core = tmp_path / "socket.dll"
    core.write_bytes(b"test")
    cfg = load_config(DEFAULT_CONFIG)
    actions = source_hashes(replace(cfg, paths=replace(cfg.paths, luasocket=core)))
    handoff = actions | teacher
    training = sources.execution_sources(handoff)
    assert {
        k.removeprefix("isaacvision/"): v for k, v in teacher.items()
    }.items() < training.items()
    for name in (
        "gym/mod/iv_scene.lua",
        "gym/observation/public.py",
        "models/worldtoken/n1.py",
        "models/worldtoken/actor.py",
        "models/worldtoken/weights.py",
        "pretrain/data/demonstration.py",
        "pretrain/data/packing.py",
        "pretrain/evaluation/play.py",
        "pretrain/training/learner.py",
        "pretrain/runtime/registration.py",
        "pretrain/pipeline/runner.py",
        "pretrain/dashboard/index.html",
        "pretrain/dashboard/app.js",
        "pretrain/dashboard/style.css",
    ):
        assert name in training
        assert f"isaacvision/{name}" not in teacher

    # Use a miniature source tree, never modify the working project.
    for name in training:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((sources._PACKAGE / name).read_bytes())
    monkeypatch.setattr(sources, "_PACKAGE", tmp_path)
    for name in (
        "other_stage/runner.py",
        "models/other/actor.py",
        "gym/diagnostics/unrelated.py",
        "config/unrelated.py",
        "pretrain/local.log",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unrelated")
    assert sources.execution_sources(handoff) == training
    assert sources.teacher_sources() == teacher
    (tmp_path / "models/worldtoken/n1.py").write_bytes(b"new model")
    assert sources.execution_sources(handoff) != training
    assert sources.teacher_sources() == teacher
    (tmp_path / "pretrain/teacher/live.py").write_bytes(b"new teacher")
    assert sources.teacher_sources() != teacher
    with pytest.raises(ValueError, match="source changed"):
        sources.execution_sources(handoff)
    (tmp_path / "pretrain/teacher/live.py").unlink()
    with pytest.raises(ValueError, match="source changed"):
        sources.execution_sources(handoff)
    (tmp_path / "pretrain/teacher/__init__.py").unlink()
    with pytest.raises(FileNotFoundError, match="pretrain/teacher"):
        sources.teacher_sources()

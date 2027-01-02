import os
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.runtime import registration as reg
from isaacvision.pretrain.runtime.artifacts import canonical, digest, new_directory, publish
from isaacvision.pretrain.runtime.budget import Budget, timestamp
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule


def test_zero_final_update_is_rejected_before_starting_a_run(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    settings = replace(
        cfg.pretrain, end_fraction=0, output_dir=tmp_path / "logs", model_dir=tmp_path / "models"
    )
    with pytest.raises(ValueError, match="end_fraction"):
        reg._roots(replace(cfg, pretrain=settings))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("package", (None, "2.13.0+cu130", "2.14.0+cpu"))
def test_training_dependency_error_explains_the_required_environment(monkeypatch, package):
    cfg = load_config(DEFAULT_CONFIG)
    recipe = load_recipe(cfg.pretrain.recipe)

    def package_version(name):
        assert name == "torch"
        if not package:
            raise PackageNotFoundError(name)
        return package

    monkeypatch.setattr(reg, "version", package_version)
    monkeypatch.setattr(reg, "bindings", lambda *args: {"baseline": "verified"})
    monkeypatch.setattr(reg, "read_baseline", lambda *args: None)
    with pytest.raises(ValueError, match=r"3\.12.*--extra training"):
        reg.execution(cfg, recipe, schedule(recipe, cfg.pretrain))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = load_config(DEFAULT_CONFIG)
    settings = replace(
        config.pretrain, output_dir=tmp_path / "runs", model_dir=tmp_path / "weights"
    )
    config = replace(config, pretrain=settings)
    recipe = load_recipe(settings.recipe)
    plan = schedule(recipe, settings)
    frozen = dict(sources=digest({p: [t.manifest() for t in ts] for p, ts in plan.items()}))
    current = dict(handoff=frozen)
    monkeypatch.setattr(reg, "execution", lambda *args: current)
    handoff = dict(
        stage="handoff",
        passed=True,
        training_eligible=False,
        bindings=frozen,
        report=dict(
            selected={"one": "a"},
            qualified={"one": ["a"]},
            sources=["selection"],
            confirmation={"sources": ["confirm"]},
        ),
    )
    monkeypatch.setattr(reg, "audit", lambda *args: handoff)
    root = reg.register(config, recipe, None, tmp_path)
    return config, recipe, root, current


def _check(config, recipe, root):
    with reg.locked(config, recipe, root, "check") as inputs:
        run = SimpleNamespace(**inputs)
        run.directory = new_directory(root, "check")
        run.start, run.id = timestamp(), root.name
        run.budget = Budget(
            run.identity["epoch"], recipe, run.plan, "check", run.prior, run.directory
        )
        run.guard = run.budget.check
        for step in (1, 1, 2, 2):
            run.budget.debit(step)
        return reg.seal(run, {"marker": "checked"}, {})


def test_immutable_stage_chain_and_nonblocking_exclusive_command(setup):
    config, recipe, root, _ = setup
    with reg.locked(config, recipe, root, "check"):
        with pytest.raises(BlockingIOError):
            with reg.locked(config, recipe, root, "check"):
                pytest.fail("second command entered the same run")
    with pytest.raises(ValueError, match="order"):
        with reg.locked(config, recipe, root, "screen"):
            pytest.fail("screen ran before check")
    result = _check(config, recipe, root)
    with reg.locked(config, recipe, root, "screen") as inputs:
        assert inputs["prior"]["updates"] == 4
        assert inputs["history"]["check"] == {"marker": "checked"}
        assert inputs["previous"] == result["sha256"]
    with pytest.raises(ValueError, match="order"):
        with reg.locked(config, recipe, root, "check"):
            pytest.fail("previously spent data was reused")


def test_registration_rejects_source_aliases_before_creating_a_new_run(setup, tmp_path):
    config, recipe, root, _ = setup
    alias = tmp_path / "alias.json"
    alias.symlink_to(root / "sources.json")
    with pytest.raises(ValueError, match="real local artifact"):
        reg.register(config, recipe, alias, tmp_path)
    assert list(root.parent.iterdir()) == [root]


@pytest.mark.parametrize("field", ["output_dir", "model_dir"])
def test_registration_never_creates_run_directories_in_the_game(setup, tmp_path, field):
    config, recipe, _, _ = setup
    game = tmp_path / "game"
    game.mkdir()
    installed = tmp_path / "installation"
    installed.symlink_to(game, target_is_directory=True)
    config = replace(
        config,
        paths=replace(config.paths, game_dir=installed),
        pretrain=replace(config.pretrain, **{field: game / field}),
    )
    with pytest.raises(ValueError, match="outside the game installation"):
        reg.register(config, recipe, None, tmp_path)
    assert not list(game.iterdir())


@pytest.mark.parametrize("field", ["model_dir", "output_dir"])
def test_registration_cannot_claim_the_configured_save_path(setup, tmp_path, field):
    config, recipe, _, _ = setup
    baseline = tmp_path / "baseline.dat"
    config = replace(
        config,
        admission=replace(config.admission, baseline_file=baseline),
        pretrain=replace(config.pretrain, **{field: baseline}),
    )
    with pytest.raises(ValueError, match="outside the save baseline"):
        reg.register(config, recipe, None, tmp_path)
    assert not baseline.exists()


def test_execution_never_reads_a_baseline_from_the_game(tmp_path, monkeypatch):
    cfg = load_config(DEFAULT_CONFIG)
    recipe = load_recipe(cfg.pretrain.recipe)
    game = tmp_path / "game"
    cfg = replace(
        cfg,
        paths=replace(cfg.paths, game_dir=game),
        admission=replace(cfg.admission, baseline_file=game / "slot.dat"),
    )
    monkeypatch.setattr(reg, "bindings", lambda *args: {"baseline": "0" * 64})
    with pytest.raises(ValueError, match="outside the game installation"):
        reg.execution(cfg, recipe, schedule(recipe, cfg.pretrain))


@pytest.mark.parametrize("filename", ("sources.json", "registration.json"))
def test_recovery_reads_each_locked_input_once(setup, monkeypatch, filename):
    config, recipe, root, _ = setup
    original = os.open
    reads = 0

    def open_once(path, *args, **kwargs):
        nonlocal reads
        if path == root / filename:
            reads += 1
            if reads > 1:
                pytest.fail(f"{filename} was reopened after locking or digest verification")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_once)
    with reg.locked(config, recipe, root, "check") as inputs:
        assert inputs["plan"] == schedule(recipe, config.pretrain)
    assert reads == 1


@pytest.mark.parametrize("fault", ("hash", "permission", "link"))
def test_recovery_requires_the_registered_private_source_file(setup, fault):
    config, recipe, root, _ = setup
    path = root / "sources.json"
    if fault == "hash":
        path.write_bytes(path.read_bytes().replace(b'"excluded":[', b'"excluded":[ '))
    elif fault == "permission":
        path.chmod(0o644)
    else:
        (root / "other.json").hardlink_to(path)
    with pytest.raises(ValueError, match="hash" if fault == "hash" else "private"):
        with reg.locked(config, recipe, root, "check"):
            pytest.fail("untrusted source plan")


def test_missing_stage_digest_cannot_disable_verification(setup):
    config, recipe, root, _ = setup
    _check(config, recipe, root)
    owner = config.pretrain.model_dir / root.name / "check.json"
    owner.write_bytes(canonical(dict(sha256=None)))
    with pytest.raises(ValueError, match="hash"):
        with reg.locked(config, recipe, root, "screen"):
            pytest.fail("a missing digest disabled the stage binding")


@pytest.mark.parametrize("fault", ("code", "file", "link", "owner", "missing", "permissions"))
def test_refuse_mutation_or_untrusted_release_before_work(setup, fault):
    config, recipe, root, current = setup
    _check(config, recipe, root)
    debit = root / "check/debit-01.json"
    if fault == "code":
        current["versions"] = {"unexpected": 1}
    elif fault == "file":
        publish(root / "check/extraneous.json", {})
    elif fault == "link":
        debit.unlink()
        debit.symlink_to(Path("debit-02.json"))
    elif fault == "missing":
        debit.unlink()
    elif fault == "owner":
        (config.pretrain.model_dir / root.name / "check.json").write_text('{"sha256":"x"}\n')
    else:
        debit.chmod(0o644)
    with pytest.raises(ValueError):
        with reg.locked(config, recipe, root, "screen"):
            pytest.fail("altered stage accepted")


def test_pause_and_train_are_mutually_exclusive():
    assert reg._preceding("evaluate", {"check", "screen", "train"})[-1] == "train"
    assert reg._preceding("evaluate", {"check", "screen", "pause", "resume"})[-1] == "resume"
    for stage in ("pause", "resume", "train", "evaluate"):
        with pytest.raises(ValueError):
            reg._preceding(stage, {"check", "screen", "pause", "train"})
